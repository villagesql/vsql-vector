// Copyright (c) 2026 VillageSQL Contributors
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License, version 2.0,
// as published by the Free Software Foundation.
//
// This program is designed to work with certain software (including
// but not limited to OpenSSL) that is licensed under separate terms,
// as designated in a particular file or component or in included license
// documentation.  The authors of MySQL hereby grant you an additional
// permission to link the program and your derivative works with the
// separately licensed software that they have either included with
// the program or referenced in the documentation.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License, version 2.0, for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301  USA

#ifndef VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_H
#define VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <type_traits>
#include <variant>
#include <vector>

namespace svector::hnsw {

// Instrumentation: process-wide counts of distance evaluations and of
// evaluate_distances() batches (one per expanded node or seed). Exposed as
// the vsql_vector.distance_calls / vsql_vector.nodes_expanded status
// variables, so a workload's search cost can be compared across index
// parameters. Relaxed ordering: these are monotonic counters read between
// workloads, never used to make a decision inside the index, so a lost
// update under contention costs a little accuracy and nothing else.
// Plain long long rather than std::atomic<long long>, because the status
// variable capability registers a long long* that the server reads directly.
// Updated with relaxed atomic builtins so concurrent searches do not tear
// them; the server's read is an ordinary load, which is fine for a counter
// sampled between workloads.
inline long long hnsw_distance_calls = 0;
inline long long hnsw_nodes_expanded = 0;

inline void hnsw_count_distances(size_t n) {
  __atomic_fetch_add(&hnsw_distance_calls, static_cast<long long>(n),
                     __ATOMIC_RELAXED);
  __atomic_fetch_add(&hnsw_nodes_expanded, 1, __ATOMIC_RELAXED);
}

namespace detail {

// std::priority_queue with clear() added: empties the queue while keeping
// the underlying container's capacity, unlike replacing the queue with a
// freshly-constructed one, which drops the capacity and forces the next
// search to reallocate.
template <typename... Args>
class PriorityQueue : public std::priority_queue<Args...> {
public:
  void clear() { c.clear(); }

private:
  using std::priority_queue<Args...>::c;
};

// The set of node keys a search has reached. One flat array of keys with
// linear probing, kept at most half full, so a lookup is usually a single
// cache miss. A std::unordered_set allocates a node per key and costs a
// second dependent miss per lookup.
//
// insert() is the only operation, so there are no erases and no tombstones.
// Occupancy is a flag rather than a reserved key value, since the key type
// belongs to the Graph and need not leave a value free.
template <typename Key>
class VisitedSet {
public:
  // Returns true if key was not in the set.
  bool insert(const Key &key) {
    const uint64_t k = to_u64(key);
    if ((m_count + 1) * 2 > m_slots.size()) grow();
    uint64_t i = mix(k) & m_mask;
    for (;;) {
      Slot &slot = m_slots[static_cast<size_t>(i)];
      if (!slot.used) {
        slot.key = k;
        slot.used = true;
        ++m_count;
        return true;
      }
      if (slot.key == k) return false;
      i = (i + 1) & m_mask;
    }
  }

  // Keeps the allocation, so a LayerOperations reused across levels and
  // inserts stops reallocating once the table fits its largest search.
  void clear() {
    if (m_count == 0) return;
    std::fill(m_slots.begin(), m_slots.end(), Slot{});
    m_count = 0;
  }

  bool empty() const { return m_count == 0; }

private:
  struct Slot {
    uint64_t key = 0;
    bool used = false;
  };

  static constexpr size_t kInitialSlots = 256;

  // An Id<> in the real graph, a plain integer in the tests.
  template <typename K>
  static auto to_u64(const K &k) -> decltype(static_cast<uint64_t>(k.value)) {
    return static_cast<uint64_t>(k.value);
  }
  template <typename K>
  static auto to_u64(const K &k)
      -> std::enable_if_t<std::is_integral_v<K>, uint64_t> {
    return static_cast<uint64_t>(k);
  }

  // splitmix64 finalizer. A key is a Column::Ref, whose low bits repeat
  // from page to page, and std::hash<uint64_t> is the identity in
  // libstdc++.
  static uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }

  void grow() {
    const size_t next = m_slots.empty() ? kInitialSlots : m_slots.size() * 2;
    std::vector<Slot> moved(next);
    const uint64_t mask = next - 1;
    for (const Slot &slot : m_slots) {
      if (!slot.used) continue;
      uint64_t i = mix(slot.key) & mask;
      while (moved[static_cast<size_t>(i)].used) i = (i + 1) & mask;
      moved[static_cast<size_t>(i)] = slot;
    }
    m_slots.swap(moved);
    m_mask = mask;
  }

  std::vector<Slot> m_slots;
  uint64_t m_mask = 0;
  size_t m_count = 0;
};

} // namespace detail

// Requirements:
//
// Graph must provide:
//   using Node = ...;
//   using NodeData = ...;
//   using DistanceType = ...;  // DefaultConstructible and LessThanComparable
//   using LevelId = ...;       // DefaultConstructible
//   using TrxRef = ...;
//   // TrxRef value meaning "no transaction", e.g. a node that is not delete
//   // marked has this as its delete_trx_ref.
//   static constexpr TrxRef EMPTY_TRX_ID = ...;
//
//   // Computes the distance between two nodes and stores the result in 'out'.
//   bool distance(const Node&, const Node&, DistanceType& out);
//
//   // Computes the distance between the query and a node and fetches
//   // the transaction reference of Node data.
//   bool distance(const NodeData&, const Node&, DistanceType&,
//                 TrxRef& trx_ref, TrxRef& delete_trx_ref);
//
//   // Replaces the contents of 'out' with the neighbours of the node.
//   // 'level' is the node's own level, as passed to search()/seed() below.
//   bool neighbours(const Node&, LevelId level, std::vector<Node>& out);
//
// Graph::Node must provide:
//   // An integer, or a type with an integer member named value.
//   using KeyType = ...;
//   KeyType key() const;
//
// Policy<Graph> must provide:
//   using Node = typename Graph::Node;
//   // Sets 'out' to whether the node is eligible for inclusion in the
//   // result set. Nodes that are not eligible are still traversed so the
//   // search can reach eligible nodes beyond them, but they never appear
//   // in search_layer()'s output or count against ef. The bool return
//   // value follows the same convention as Graph's methods above: it
//   // signals failure of the visibility check itself, not the node's
//   // visibility -- that result is carried in 'out'. trx_ref is the node's
//   // resolved trx_ref and delete_trx_ref (EMPTY_TRX_ID if not delete
//   // marked), as the distance() call that found it filled them in.
//   static bool is_visible(Graph&, const Node&, TrxRef trx_ref,
//                          TrxRef delete_trx_ref, bool& out);
template <typename Graph, template <typename> class Policy>
class LayerOperations {
public:
  using PolicyType = Policy<Graph>;
  using Node = typename Graph::Node;
  using NodeData = typename Graph::NodeData;
  using TrxRef = typename Graph::TrxRef;
  using LevelId = typename Graph::LevelId;
  enum class ExtendCandidates { No, Yes };
  enum class KeepPrunedConnections { No, Yes };

  // Creates a search context for a single query node. The query may be a
  // NodeData not yet present in the graph (e.g. the vector being inserted
  // or searched for) or an existing Node already stored in the graph. The
  // object may be reused to perform multiple searches for the same query
  // by calling search()/seed() repeatedly.
  LayerOperations(Graph &graph, const NodeData &query);
  LayerOperations(Graph &graph, const Node &query);

  // LayerOperations follows a two-step protocol. Step 1 -- search() or
  // seed() -- gathers a result set and puts the object in the Consume
  // state; step 2 -- exactly one of consume_all(), consume_simple() or
  // consume_heuristic() -- extracts it and puts the object back in the
  // Init state.

  // Step 1: executes the search from the entry points (Algorithm 2,
  // SEARCH-LAYER). At most ef visible candidates are retained during the
  // search; invisible candidates are still traversed but never retained,
  // so they don't count against ef or appear in the result. level is the
  // level entry_points (and every node this call will traverse to) live
  // at -- carried into this object's state for the paired consume_*() call
  // and any neighbours() lookups this call makes itself. If track_trx is
  // set, the creator trx_ref of each retained result is kept alongside it
  // and can be extracted by consume_all()/consume_simple(); it is meant for
  // the bottom layer of a locking read, and costs nothing when unset.
  // Returns true if a graph operation fails.
  bool search(const std::vector<Node> &entry_points, LevelId level, uint32_t ef,
              bool track_trx = false);

  // Step 1, traversal-free variant: evaluates the distance from the query
  // to each element of candidates directly (Algorithm 2, lines 1-3,
  // without the expansion loop), for callers that already know the exact
  // set to select from and don't need search()'s neighbourhood traversal
  // (e.g. shrink_neighbours() re-selecting among a node's existing
  // neighbours plus one new one). level is the level candidates live at,
  // kept for the same reason as in search() above. Returns true if a
  // graph operation fails.
  bool seed(const std::vector<Node> &candidates, LevelId level);

  // Step 2, variant A: extracts every node found by the preceding
  // search()/seed() call, ordered by increasing distance from the query
  // node (nearest first). If trx_refs is non-null, it is replaced with the
  // creator trx_ref of each node in out, in the same order; this requires
  // that search() was called with track_trx set.
  void consume_all(std::vector<Node> &out,
                   std::vector<TrxRef> *trx_refs = nullptr);

  // Step 2, variant B: extracts the M elements of the preceding
  // search()/seed() call's result nearest to the query node, ordered by
  // increasing distance (Algorithm 3, SELECT-NEIGHBORS-SIMPLE). trx_refs
  // behaves as in consume_all(), truncated to the same M elements.
  void consume_simple(uint32_t M, std::vector<Node> &out,
                      std::vector<TrxRef> *trx_refs = nullptr);

  // Step 2, variant C: selects up to M elements of the preceding
  // search()/seed() call's result via the heuristic (Algorithm 4,
  // SELECT-NEIGHBORS-HEURISTIC): elements are taken nearest-first
  // (optionally extended with their neighbours), and admitted only if
  // they are closer to the query node than to every element already
  // selected -- this favours diversity over picking the M nearest
  // overall. If keep_pruned_connections is set, remaining slots are
  // backfilled from the elements that were rejected by that check.
  // Returns true if a graph operation fails, in which case out is left
  // unchanged. If candidate_pool is non-null, it's filled with the full
  // preceding search()/seed() result (i.e. what consume_all() would have
  // produced), regardless of extend_candidates -- for callers that, like
  // Algorithm 1's "ep <- W" step, need that alongside the narrowed
  // result and would otherwise have to re-seed() it at the cost of
  // recomputing its distances.
  bool consume_heuristic(uint32_t M, ExtendCandidates extend_candidates,
                         KeepPrunedConnections keep_pruned_connections,
                         std::vector<Node> &out,
                         std::vector<Node> *candidate_pool = nullptr);

  // Resets the search state, allowing the object to be reused for another
  // search with the current query node kept. Puts the object back in the
  // Init state.
  void reset();

  // Resets the search state and rebinds the object to a new query node.
  void reset(const NodeData &query);
  void reset(const Node &query);

private:
  // Init: no result is pending consumption, either because no search()/
  // seed() call has been made yet or because the last one's result was
  // already consumed. Consume: search()/seed() has populated a result
  // pending exactly one consume_*() call.
  enum class State { Init, Consume };

  using Distance = typename Graph::DistanceType;

  struct Candidate {
    Node node;
    Distance distance{};

    Candidate(Node n) : node(std::move(n)) {}

    bool operator<(const Candidate &rhs) const {
      return distance < rhs.distance;
    }
  };

  // A retained result that also carries its creator trx_ref. Used for the
  // result set only when the search tracks trx_refs (locking reads), so
  // other searches don't pay for the extra field.
  struct LockingCandidate {
    Candidate candidate;
    TrxRef trx_ref = Graph::EMPTY_TRX_ID;

    bool operator<(const LockingCandidate &rhs) const {
      return candidate < rhs.candidate;
    }
  };

  // The trx_ref and delete_trx_ref the distance() call resolved for a
  // candidate. Needed only until the candidate's visibility is decided (and,
  // for trx_ref, until it is admitted to the result set), so it lives in a
  // transient buffer parallel to m_expand_buf rather than in Candidate.
  struct TrxPair {
    TrxRef trx_ref = Graph::EMPTY_TRX_ID;
    TrxRef delete_trx_ref = Graph::EMPTY_TRX_ID;
  };

  template <typename T> struct MinComparator {
    bool operator()(const T &lhs, const T &rhs) const { return rhs < lhs; }
  };

  template <typename T> struct MaxComparator {
    bool operator()(const T &lhs, const T &rhs) const { return lhs < rhs; }
  };

  template <typename T>
  using MinQueue = detail::PriorityQueue<T, std::vector<T>, MinComparator<T>>;

  template <typename T>
  using MaxQueue = detail::PriorityQueue<T, std::vector<T>, MaxComparator<T>>;

  // The result set is m_results, or m_locking_results when m_track_trx is
  // set; exactly one of them is in use for a given search. These helpers
  // hide which.
  bool results_empty() const;
  size_t results_size() const;
  const Candidate &results_top() const;
  void results_pop();
  void results_push(const Candidate &candidate, const TrxPair &trx);

  // Moves the search result into out, consuming it in the process.
  // The output vector is replaced with the search result, ordered by
  // increasing distance from the query node (nearest first). If trx_refs is
  // non-null it is filled in the same order. Leaves m_candidates and
  // m_visited as-is; the next search()/seed() call is responsible for
  // discarding them via reset().
  void consume_result(std::vector<Node> &out, std::vector<TrxRef> *trx_refs);

  // Fills in the distance for each candidate from index begin onward.
  // Elements before begin are assumed to already carry a valid distance
  // (e.g. copied over from a prior search()/seed() result) and are left
  // untouched. If trx is non-null it is resized to candidates.size() and
  // trx[i] receives the trx_ref/delete_trx_ref resolved for candidates[i]
  // (EMPTY_TRX_ID for a Node query, which resolves neither). Returns true if
  // a graph operation fails.
  bool evaluate_distances(std::vector<Candidate> &candidates, size_t begin = 0,
                          std::vector<TrxPair> *trx = nullptr);

  // Seeds m_visited, m_candidates and m_results from the entry points
  // (Algorithm 2, lines 1-3). Returns true if a graph operation fails.
  // The public search() and seed() both wrap this, after their own reset().
  bool seed_impl(const std::vector<Node> &entry_points);

  // Expands node's neighbourhood into m_candidates and m_results
  // (Algorithm 2, lines 9-17). Returns true if a graph operation fails.
  bool expand(const Node &node, uint32_t ef);

  // Extends m_expand_buf, holding W, with each of its candidates'
  // neighbours (Algorithm 4, lines 3-7), evaluating distances only for the
  // newly-added ones -- W's own are already known from the preceding
  // search()/seed() call. Only called for ExtendCandidates::Yes. Returns
  // true if a graph operation fails.
  bool extend_with_neighbours();

  // Returns true if a graph operation fails. On success, sets dominated
  // to whether e is closer to some element of result than to the query
  // node -- i.e. whether some element of result already "covers" e
  // (Algorithm 4, line 11, negated).
  bool is_dominated(const Candidate &e, const std::vector<Node> &result,
                    bool &dominated);

  Graph &m_graph;
  std::variant<Node, NodeData> m_query;
  State m_state = State::Init;

  // Level of the nodes passed to the most recent search()/seed() call --
  // every node reachable from them via neighbours() lives at this same
  // level. Set fresh by each such call rather than by reset(), since a
  // single LayerOperations object is reused across levels (e.g. INSERT's
  // descent through the graph).
  LevelId m_level{};

  detail::VisitedSet<typename Node::KeyType> m_visited;
  MinQueue<Candidate> m_candidates;
  MaxQueue<Candidate> m_results;
  // Used in place of m_results when m_track_trx is set.
  MaxQueue<LockingCandidate> m_locking_results;
  bool m_track_trx = false;

  // Scratch buffers reused across calls, so that repeated operations
  // don't reallocate their backing storage. Cleared by reset(); methods
  // that repurpose them for a second role within a single call (e.g.
  // consume_heuristic()) clear them again as needed.
  std::vector<Node> m_neighbour_buf;
  std::vector<Candidate> m_expand_buf;
  // trx_ref/delete_trx_ref of each m_expand_buf element, while seed_impl()
  // and expand() decide their visibility. Not otherwise meaningful.
  std::vector<TrxPair> m_trx_buf;
};

} // namespace svector::hnsw

#endif // VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_H
