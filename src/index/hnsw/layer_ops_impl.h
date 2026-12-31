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

// Out-of-line template definitions for LayerOperations, declared in
// layer_ops.h. Split out into this header (rather than folded into
// layer_ops.h directly) so a caller can explicitly instantiate
// LayerOperations for its own Graph/Policy without also linking against a
// production Graph type -- see layer_ops.cc for the IndexGraph
// instantiation, and unittest/layer_ops_test.cc for the standalone-mock
// instantiation.

#ifndef VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_IMPL_H
#define VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_IMPL_H

#include <cassert>
#include <type_traits>

#include "layer_ops.h"

namespace svector::hnsw {

template <typename Graph, template <typename> class Policy>
LayerOperations<Graph, Policy>::LayerOperations(Graph &graph,
                                                const NodeData &query)
    : m_graph(graph), m_query(query) {}

template <typename Graph, template <typename> class Policy>
LayerOperations<Graph, Policy>::LayerOperations(Graph &graph, const Node &query)
    : m_graph(graph), m_query(query) {}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::search(
    const std::vector<Node> &entry_points, LevelId level, uint32_t ef,
    bool track_trx) {
  reset();
  m_level = level;
  m_track_trx = track_trx;
  // A search visits several nodes per unit of ef (about 6 at ef=200 with
  // M=16, more at small ef). Sizing for that up front saves regrowing the
  // set during the search.
  m_visited.reserve(size_t{ef} * 8);

  if (seed_impl(entry_points)) {
    return true;
  }

  // Algorithm 2, lines 4-8: repeatedly expand the nearest unexpanded
  // candidate until the closest remaining candidate is further than the
  // furthest element already found.
  while (!m_candidates.empty()) {
    Candidate c = m_candidates.top();
    m_candidates.pop();

    // Algorithm 2, line 7: distance(c, q) > distance(f, q). With MVCC,
    // elements in C may be invisible and are excluded from W. Consequently,
    // W may contain fewer than ef elements even when C is large. Continue
    // expanding until W is full before applying the usual stopping condition.
    // TODO(villagesql-indexing): MVCC visibility can cause the search to
    // visit and retain more nodes than usual. Consider configurable limits
    // on nodes visited, nodes retained in C, and memory usage, trading
    // recall for bounded latency and memory.
    if (results_size() >= ef && results_top() < c) {
      break;
    }
    if (expand(c.node, ef)) {
      return true;
    }
  }

  m_state = State::Consume;
  return false;
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::seed(const std::vector<Node> &candidates,
                                          LevelId level) {
  reset();
  m_level = level;

  if (seed_impl(candidates)) {
    return true;
  }

  m_state = State::Consume;
  return false;
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::consume_all(
    std::vector<Node> &out, std::vector<TrxRef> *trx_refs) {
  assert(m_state == State::Consume);
  m_state = State::Init;
  consume_result(out, trx_refs);
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::consume_simple(
    uint32_t M, std::vector<Node> &out, std::vector<TrxRef> *trx_refs) {
  assert(m_state == State::Consume);
  m_state = State::Init;

  // Algorithm 3, SELECT-NEIGHBORS-SIMPLE: return the M elements of the
  // preceding search()/seed() result nearest to the query node. That
  // result is already ordered by increasing distance once extracted, so
  // this is just a truncation, with no distance computation or sort of
  // its own.
  consume_result(out, trx_refs);
  if (out.size() > M) {
    out.resize(M);
    if (trx_refs) {
      trx_refs->resize(M);
    }
  }
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::results_empty() const {
  return m_track_trx ? m_locking_results.empty() : m_results.empty();
}

template <typename Graph, template <typename> class Policy>
size_t LayerOperations<Graph, Policy>::results_size() const {
  return m_track_trx ? m_locking_results.size() : m_results.size();
}

template <typename Graph, template <typename> class Policy>
const typename LayerOperations<Graph, Policy>::Candidate &
LayerOperations<Graph, Policy>::results_top() const {
  return m_track_trx ? m_locking_results.top().candidate : m_results.top();
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::results_pop() {
  if (m_track_trx) {
    m_locking_results.pop();
  } else {
    m_results.pop();
  }
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::results_push(const Candidate &candidate,
                                                  const TrxPair &trx) {
  if (m_track_trx) {
    m_locking_results.push(LockingCandidate{candidate, trx.trx_ref});
  } else {
    m_results.push(candidate);
  }
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::consume_result(
    std::vector<Node> &out, std::vector<TrxRef> *trx_refs) {
  // trx_refs are only collected when search() was asked to track them.
  assert(trx_refs == nullptr || m_track_trx);

  out.clear();
  if (trx_refs) {
    trx_refs->clear();
  }
  if (results_empty()) {
    return;
  }

  // The result set is a max-heap (largest distance first). Fill out
  // back-to-front as we pop, so the final order is ascending by distance
  // without a separate reverse pass.
  out.resize(results_size());
  if (trx_refs) {
    trx_refs->resize(out.size());
  }
  for (auto i = out.size(); i-- > 0;) {
    if (m_track_trx) {
      const LockingCandidate &top = m_locking_results.top();
      out[i] = top.candidate.node;
      if (trx_refs) {
        (*trx_refs)[i] = top.trx_ref;
      }
    } else {
      out[i] = m_results.top().node;
    }
    results_pop();
  }
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::reset() {
  m_state = State::Init;

  m_visited.clear();
  m_candidates.clear();
  m_results.clear();
  m_locking_results.clear();
  m_track_trx = false;

  m_expand_buf.clear();
  m_trx_buf.clear();
  m_neighbour_buf.clear();
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::reset(const NodeData &query) {
  m_query = query;
  reset();
}

template <typename Graph, template <typename> class Policy>
void LayerOperations<Graph, Policy>::reset(const Node &query) {
  m_query = query;
  reset();
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::consume_heuristic(
    uint32_t M, ExtendCandidates extend_candidates,
    KeepPrunedConnections keep_pruned_connections, std::vector<Node> &out,
    std::vector<Node> *candidate_pool) {
  assert(m_state == State::Consume);
  assert(!m_track_trx); // The heuristic is not used for locking reads.
  m_state = State::Init;

  // Algorithm 4, line 2: W <- C. C is exactly the preceding search()/
  // seed() result, with distances already known from that call -- unlike
  // a fresh candidate list, no evaluate_distances() call is needed here.
  m_expand_buf.clear();
  m_expand_buf.reserve(m_results.size());
  while (!m_results.empty()) {
    m_expand_buf.push_back(m_results.top());
    m_results.pop();
  }

  // Some callers (e.g. INSERT's "ep <- W" step, Algorithm 1 line 17) need
  // the full pre-heuristic candidate pool alongside the narrowed result,
  // since the two serve different purposes -- W keeps being used as the
  // entry point for the next layer down, distinct from the neighbours
  // actually linked at this layer. Filled from m_expand_buf before the
  // optional extension below potentially grows it, so this always reflects
  // W itself, not the extended set.
  if (candidate_pool) {
    candidate_pool->clear();
    candidate_pool->reserve(m_expand_buf.size());
    for (auto it = m_expand_buf.rbegin(); it != m_expand_buf.rend(); ++it) {
      candidate_pool->push_back(it->node);
    }
  }

  // Algorithm 4, lines 3-8: optionally extend W with each candidate's
  // neighbours.
  if (extend_candidates == ExtendCandidates::Yes && extend_with_neighbours()) {
    return true;
  }

  // m_candidates still holds the preceding search()/seed() call's own
  // traversal frontier (search()/seed() only clear it on their next call,
  // not on ours -- see consume_result()'s doc comment); it's unrelated to
  // the heuristic's W-processing queue built here, so it must be cleared
  // before being repurposed as that queue.
  m_candidates.clear();
  for (const Candidate &candidate : m_expand_buf) {
    m_candidates.push(candidate);
  }

  // R is accumulated into m_neighbour_buf rather than out directly, so
  // that out is left unchanged if a later graph operation fails.
  m_neighbour_buf.clear();

  // Wd reuses m_expand_buf now that its contents have been copied into
  // the m_candidates heap above. Discarded candidates land in it in
  // ascending-distance order for free, since they're rejected in the
  // same nearest-first order they're popped off W.
  m_expand_buf.clear();

  // Algorithm 4, lines 9-14.
  while (!m_candidates.empty() && m_neighbour_buf.size() < M) {
    Candidate e = m_candidates.top();
    m_candidates.pop();

    bool dominated = false;
    if (is_dominated(e, m_neighbour_buf, dominated)) {
      return true;
    }

    if (dominated) {
      m_expand_buf.push_back(std::move(e));
    } else {
      m_neighbour_buf.push_back(std::move(e.node));
    }
  }

  // Algorithm 4, lines 15-17: backfill from the discarded candidates,
  // nearest-first.
  if (keep_pruned_connections == KeepPrunedConnections::Yes) {
    for (size_t i = 0; i < m_expand_buf.size() && m_neighbour_buf.size() < M;
         ++i) {
      m_neighbour_buf.push_back(std::move(m_expand_buf[i].node));
    }
  }

  out.clear();
  out.reserve(m_neighbour_buf.size());
  for (Node &node : m_neighbour_buf) {
    out.push_back(std::move(node));
  }
  return false;
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::extend_with_neighbours() {
  // Algorithm 4, lines 3-7: extend W with each candidate's neighbours.
  // Only the candidates already in m_expand_buf when this is called (W
  // itself) are walked for their neighbours, not the ones appended below,
  // so the count is snapshotted first.
  const size_t original_count = m_expand_buf.size();
  for (size_t i = 0; i < original_count; ++i) {
    if (m_graph.neighbours(m_expand_buf[i].node, m_level, m_neighbour_buf)) {
      return true;
    }
    for (const Node &neighbour : m_neighbour_buf) {
      if (m_visited.insert(neighbour.key())) {
        m_expand_buf.emplace_back(neighbour);
      }
    }
  }

  // The original candidates' distances are already known (from the
  // preceding search()/seed() call); only the newly-appended ones need
  // evaluating.
  return evaluate_distances(m_expand_buf, original_count);
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::is_dominated(
    const Candidate &e, const std::vector<Node> &result, bool &dominated) {
  // Algorithm 4, line 11 (negated): does some element of result already
  // cover e, i.e. is it closer to e than the query node is?
  for (const Node &r : result) {
    Distance dist_er{};
    if (m_graph.distance(e.node, r, dist_er)) {
      return true;
    }
    if (dist_er < e.distance) {
      dominated = true;
      return false;
    }
  }
  dominated = false;
  return false;
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::evaluate_distances(
    std::vector<Candidate> &candidates, size_t begin,
    std::vector<TrxPair> *trx) {
  if (trx) {
    trx->resize(candidates.size());
  }
  // Distance computations are independent and could be parallelized
  // if Graph::distance() is thread-safe.
  for (size_t i = begin; i < candidates.size(); ++i) {
    Candidate &candidate = candidates[i];
    TrxPair resolved;
    bool failed = std::visit(
        [&](const auto &query) {
          using QueryType = std::decay_t<decltype(query)>;
          // A Node query is used under AlwaysVisiblePolicy.
          if constexpr (std::is_same_v<QueryType, Node>) {
            return m_graph.distance(query, candidate.node, candidate.distance);
          } else {
            return m_graph.distance(query, candidate.node, candidate.distance,
                                    resolved.trx_ref, resolved.delete_trx_ref);
          }
        },
        m_query);
    if (failed) {
      return true;
    }
    if (trx) {
      (*trx)[i] = resolved;
    }
  }
  return false;
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::seed_impl(
    const std::vector<Node> &entry_points) {
  // The callers must have already reset() the state.
  assert(m_state == State::Init);
  assert(m_visited.empty());
  assert(m_candidates.empty());
  assert(m_results.empty());
  assert(m_expand_buf.empty());

  // If the query is an existing graph node, mark it visited up front so it
  // cannot reappear as its own candidate during neighbour expansion.
  if (const Node *query_node = std::get_if<Node>(&m_query)) {
    m_visited.insert(query_node->key());
  }

  // Algorithm 2, lines 1-3: v = C = W = ep.
  for (const Node &node : entry_points) {
    if (m_visited.insert(node.key())) {
      m_expand_buf.emplace_back(node);
    }
  }

  if (evaluate_distances(m_expand_buf, 0, &m_trx_buf)) {
    return true;
  }

  for (size_t i = 0; i < m_expand_buf.size(); ++i) {
    const Candidate &candidate = m_expand_buf[i];
    const TrxPair &trx = m_trx_buf[i];
    m_candidates.push(candidate);

    // Invisible entry points are still traversed from, but must not seed
    // the result set.
    bool visible = false;
    if (PolicyType::is_visible(m_graph, candidate.node, trx.trx_ref,
                               trx.delete_trx_ref, visible)) {
      return true;
    }
    if (visible) {
      results_push(candidate, trx);
    }
  }
  return false;
}

template <typename Graph, template <typename> class Policy>
bool LayerOperations<Graph, Policy>::expand(const Node &node, uint32_t ef) {
  if (m_graph.neighbours(node, m_level, m_neighbour_buf)) {
    return true;
  }

  // Algorithm 2, lines 10-11: v = v U e, for each unvisited neighbour.
  m_expand_buf.clear();
  for (const Node &neighbour : m_neighbour_buf) {
    if (m_visited.insert(neighbour.key())) {
      m_expand_buf.emplace_back(neighbour);
    }
  }

  if (evaluate_distances(m_expand_buf, 0, &m_trx_buf)) {
    return true;
  }

  for (size_t i = 0; i < m_expand_buf.size(); ++i) {
    const Candidate &candidate = m_expand_buf[i];
    const TrxPair &trx = m_trx_buf[i];
    // Algorithm 2, line 13: distance(e, q) < distance(f, q) or |W| < ef.
    if (results_size() < ef || candidate < results_top()) {
      m_candidates.push(candidate);

      // Invisible candidates are still traversed so the search can reach
      // visible nodes beyond them, but must not enter the result set or
      // count against ef.
      bool visible = false;
      if (Policy<Graph>::is_visible(m_graph, candidate.node, trx.trx_ref,
                                    trx.delete_trx_ref, visible)) {
        return true;
      }
      if (visible) {
        results_push(candidate, trx);
        if (results_size() > ef) {
          results_pop();
        }
      }
    }
  }
  return false;
}

} // namespace svector::hnsw

#endif // VILLAGESQL_VSQL_VECTOR_SRC_INDEX_HNSW_LAYER_OPS_IMPL_H
