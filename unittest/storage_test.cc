// Copyright (c) 2026 VillageSQL Contributors
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License, version 2.0,
// as published by the Free Software Foundation.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License, version 2.0, for more details.

// Standalone, assert()-based unit test for the SVECTOR column storage layer
// (svector::MultiColumnStore / ColumnStore), driven WITHOUT InnoDB or the
// server. The storage primitives (Page/Segment/MtrCtx) in
// <villagesql/preview/storage_api.h> call through a vtable
// (vsql::preview_storage::detail::g_abi) that the server normally populates
// with InnoDB-backed functions. Here we install an in-memory fake backend --
// a map of page-number -> fixed-size page buffer -- so the real storage code
// can run in a plain unit-test process.
//
// PURPOSE: reproduce BUG 7 -- the multi-segment level-store page-allocation
// bug. The HNSW IndexStore lays out per-level stores across 2 segments
// (Primary = level 0, Secondary = levels >= 1). Segments are created ONCE, on
// the primary (level-0) root page (MultiColumnStore::create ->
// Segment::create). A level >= 1 store's root page is allocated later by
// init_root_page() and formatted with num_segments = 0. But ColumnStore::insert
// reads its segment header from the store's OWN root page --
// Segment::get_header(root_page, 0) (src/storage/storage.cc) -- which for a
// level >= 1 store has num_segments == 0, so Segment::get_header aborts on
// `assert(seg_no < num_segments)` (storage_api.h). The fix (owned by the
// storage layer) is for a non-primary store's insert to source the segment
// from the PRIMARY root page at its assigned segment index (Secondary), the
// way init_root_page() already does. Until then, the test below documents the
// crash: an insert into a level >= 1 store aborts.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <villagesql/preview/storage_api.h>

#include "../src/storage/storage.h"

namespace {

using vsql::preview_storage::Column;
using vsql::preview_storage::Page;
using vsql::preview_storage::Segment;
using vsql::preview_storage::Space;

// -------------------------------------------------------------------------
// In-memory fake storage backend (stand-in for InnoDB's g_abi vtable).
// Single-threaded; latches are bookkeeping no-ops. Pages are fixed-size
// buffers kept in a std::map (node pointers are stable, so a page's data
// pointer stays valid for the life of the store).
// -------------------------------------------------------------------------
class FakeStorage {
public:
  static constexpr uint32_t kPageSize = 16384;

  // std::map: element addresses are stable across insertions, so the
  // unsigned char* we hand back from get_data stays valid.
  std::map<uint32_t, std::vector<unsigned char>> pages;
  uint32_t next_page = 1;
  // A single fake mtr token (non-null). Its identity is irrelevant to the
  // fake; the real code only needs a non-null ref back from mtr_start.
  int mtr_token = 0;

  static FakeStorage &instance() {
    static FakeStorage s;
    return s;
  }

  std::vector<unsigned char> &page(uint32_t num) {
    auto it = pages.find(num);
    assert(it != pages.end());
    return it->second;
  }

  uint32_t allocate() {
    uint32_t num = next_page++;
    pages.emplace(num, std::vector<unsigned char>(kPageSize, 0));
    return num;
  }
};

// Big-endian integer write, matching Page::mach_read_from_* (storage_api.h).
void be_write(unsigned char *p, uint64_t value, int bytes) {
  for (int i = bytes - 1; i >= 0; --i) {
    p[i] = static_cast<unsigned char>(value & 0xFF);
    value >>= 8;
  }
}

// ---- g_abi function implementations ----

vef_storage_mtr_ref_t
fake_mtr_start(void * /*buffer*/, uint32_t /*buffer_size*/,
               uint32_t * /*required_size*/, uint32_t * /*required_alignment*/,
               char * /*error_msg*/, uint32_t /*error_msg_len*/) {
  return &FakeStorage::instance().mtr_token;
}

void fake_mtr_commit(vef_storage_mtr_ref_t /*ref*/) {}

// The fake server prefix holds only the segment count, followed by the segment
// headers. The extension must rely on the reported root info, not on the
// layout.
constexpr uint32_t kFakeNumSegmentsOff = VEF_STORAGE_PAGE_HEADER_SIZE;

void fake_fill_root_info(uint8_t num_segments, vef_storage_root_info_t *info) {
  info->headers_offset = 1;
  info->reserved_size = 1 + num_segments * VEF_STORAGE_SEGMENT_HEADER_SIZE;
  info->num_segments = num_segments;
}

int fake_segment_create(vef_storage_space_ref_t /*space_ref*/,
                        uint8_t num_segments, vef_storage_trx_ref_t /*trx_ref*/,
                        vef_storage_page_num_t *root_page_num_p,
                        vef_storage_root_info_t *info, char * /*error_msg*/,
                        uint32_t /*error_msg_len*/) {
  auto &fs = FakeStorage::instance();
  uint32_t root = fs.allocate();
  fs.page(root)[kFakeNumSegmentsOff] = num_segments;
  fake_fill_root_info(num_segments, info);
  *root_page_num_p = root;
  return VEF_STORAGE_SUCCESS;
}

int fake_segment_drop(vef_storage_space_ref_t, vef_storage_trx_ref_t,
                      vef_storage_page_num_t, char *, uint32_t) {
  return VEF_STORAGE_SUCCESS;
}

int fake_page_load(vef_storage_block_ref_t *block_p, uint64_t *position_p,
                   unsigned char **data_p, uint32_t *data_size_p,
                   vef_storage_space_ref_t /*space_ref*/,
                   vef_storage_page_num_t page_num,
                   vef_storage_latch_t /*latch_mode*/,
                   vef_storage_mtr_ref_t /*mtr_ref*/, char * /*error_msg*/,
                   uint32_t /*error_msg_len*/) {
  auto &fs = FakeStorage::instance();
  auto it = fs.pages.find(page_num);
  if (it == fs.pages.end())
    return VEF_STORAGE_ERROR_PAGE_LOAD;
  unsigned char *data = it->second.data();
  *block_p = data;        // block ref == page data pointer
  *position_p = page_num; // stored position (non-INVALID -> release works)
  *data_p = data;
  *data_size_p = FakeStorage::kPageSize;
  return VEF_STORAGE_SUCCESS;
}

int fake_page_allocate_and_load(vef_storage_block_ref_t *block_p,
                                vef_storage_page_num_t *page_num_p,
                                unsigned char **data_p, uint32_t *data_size_p,
                                unsigned char * /*segment_header*/,
                                vef_storage_mtr_ref_t /*mtr_ref*/,
                                char * /*error_msg*/,
                                uint32_t /*error_msg_len*/) {
  auto &fs = FakeStorage::instance();
  uint32_t num = fs.allocate();
  unsigned char *data = fs.page(num).data();
  *block_p = data;
  *page_num_p = num;
  *data_p = data;
  *data_size_p = FakeStorage::kPageSize;
  return VEF_STORAGE_SUCCESS;
}

int fake_page_latch(vef_storage_block_ref_t, uint64_t, vef_storage_latch_t,
                    vef_storage_mtr_ref_t, char *, uint32_t) {
  return VEF_STORAGE_SUCCESS;
}

int fake_page_release(vef_storage_block_ref_t, uint64_t, vef_storage_mtr_ref_t,
                      char *, uint32_t) {
  return VEF_STORAGE_SUCCESS;
}

uint32_t fake_page_get_size(vef_storage_space_ref_t /*space_ref*/) {
  return FakeStorage::kPageSize;
}

void fake_page_write_integer(vef_storage_block_ref_t block,
                             vef_storage_page_offset_t offset, uint64_t value,
                             vef_storage_integer_bytes_t bytes,
                             vef_storage_mtr_ref_t /*mtr_ref*/) {
  auto *p = static_cast<unsigned char *>(block) + offset;
  switch (bytes) {
  case VEF_STORAGE_PAGE_INT_1BYTE:
    be_write(p, value, 1);
    break;
  case VEF_STORAGE_PAGE_INT_2BYTES:
    be_write(p, value, 2);
    break;
  case VEF_STORAGE_PAGE_INT_4BYTES:
    be_write(p, value, 4);
    break;
  case VEF_STORAGE_PAGE_INT_6BYTES:
    be_write(p, value, 6);
    break;
  case VEF_STORAGE_PAGE_INT_8BYTES:
    be_write(p, value, 8);
    break;
  default:
    assert(false);
  }
}

void fake_page_write_string(vef_storage_block_ref_t block,
                            vef_storage_page_offset_t offset,
                            const unsigned char *str, uint32_t len,
                            vef_storage_mtr_ref_t /*mtr_ref*/) {
  std::memcpy(static_cast<unsigned char *>(block) + offset, str, len);
}

int fake_segment_root_info(vef_storage_block_ref_t block,
                           vef_storage_root_info_t *info, char *, uint32_t) {
  const auto *page = static_cast<const unsigned char *>(block);
  const uint8_t num_segments = page[kFakeNumSegmentsOff];
  if (num_segments == 0) {
    return VEF_STORAGE_ERROR_INVALID_ARGUMENT;
  }
  fake_fill_root_info(num_segments, info);
  return VEF_STORAGE_SUCCESS;
}

int fake_segment_format_secondary_root(vef_storage_block_ref_t block,
                                       const unsigned char *segment_header,
                                       vef_storage_mtr_ref_t,
                                       vef_storage_root_info_t *info, char *,
                                       uint32_t) {
  auto *page = static_cast<unsigned char *>(block);
  page[kFakeNumSegmentsOff] = 1;
  std::memcpy(page + kFakeNumSegmentsOff + 1, segment_header,
              VEF_STORAGE_SEGMENT_HEADER_SIZE);
  fake_fill_root_info(1, info);
  return VEF_STORAGE_SUCCESS;
}

const vef_preview_storage_t kFakeAbi = {
    /*version=*/VEF_STORAGE_SE_INTF_VERSION,
    fake_mtr_start,
    fake_mtr_commit,
    fake_segment_create,
    fake_segment_drop,
    fake_page_load,
    fake_page_allocate_and_load,
    fake_page_latch,
    fake_page_release,
    fake_page_get_size,
    fake_page_write_integer,
    fake_page_write_string,
    fake_segment_root_info,
    fake_segment_format_secondary_root,
};

void install_fake_abi() { vsql::preview_storage::detail::g_abi = &kFakeAbi; }

// -------------------------------------------------------------------------

// Reproduces BUG 7. Mirrors the HNSW IndexStore's two-segment layout:
// Primary (segment 0, level-0 store) and Secondary (segment 1, level >= 1
// stores). A first insert into the level-1 store takes the pessimistic path
// (no free data page yet) and calls Segment::get_header(own_root_page, 0),
// which aborts because that store's root page has num_segments == 0.
//
// Expected on the CURRENT (buggy) code: abort with
//   "Assertion failed: (seg_no < num_segments) ... storage_api.h"
// When the storage layer is fixed to source the segment from the primary root
// page at the store's segment index, this insert succeeds and the final
// assert(!failed) holds.
void test_insert_into_level1_store_hits_segment_bug() {
  install_fake_abi();

  char err[512] = {};
  constexpr uint16_t kColLen = 16; // arbitrary fixed column width

  svector::MultiColumnStore mcs;
  std::vector<svector::Storage_spec> specs;
  specs.push_back({kColLen, "L0"}); // primary   (segment 0)
  specs.push_back({kColLen, "L1"}); // secondary (segment 1)

  // 2 segments: Primary + Secondary, exactly like IndexStore::create for
  // level-0 vs level>=1.
  bool failed = mcs.create(/*space_ref=*/1, /*trx_ref=*/1, specs,
                           /*num_segments=*/2, err, sizeof(err));
  assert(!failed && "MultiColumnStore::create should succeed");

  // Materialize the level-1 store's root page from the Secondary segment
  // (seg_idx = 1), root_idx = 1 -- exactly what IndexStore does for a new
  // higher level.
  failed = mcs.init_root_page(/*seg_idx=*/1, /*root_idx=*/1, err, sizeof(err));
  assert(!failed && "init_root_page for the level-1 store should succeed");

  // Insert into the level-1 store. First insert -> no free data page ->
  // pessimistic path -> Segment::get_header(own_root_page, 0). That root page
  // has num_segments == 0, so this aborts on the current (buggy) code.
  std::vector<unsigned char> value(kColLen, 0x7);
  Column::Data col_data{value.data(), static_cast<uint32_t>(value.size())};
  Column::Ref col_ref = Column::EMPTY_REF;

  vsql::preview_storage::MtrCtx mtr_ctx;
  auto mtr = mtr_ctx.start();
  failed = mcs.m_stores[1].insert(mtr, /*trx_ref=*/1, col_data, col_ref, err,
                                  sizeof(err));
  mtr_ctx.commit();

  // Only reached once the bug is fixed; documents the intended post-fix
  // behavior.
  assert(!failed && "insert into level-1 store should succeed once BUG 7 is "
                    "fixed (segment sourced from primary root page)");
}

// Regression test for the reload path of the segment fix. A store reopened via
// MultiColumnStore::load() (the reopen-table path -- ALTER, restart, second
// connection) must restore each store's
// m_primary_root_page_ref/m_segment_index, exactly as create() does. Otherwise
// the PRIMARY store's m_primary_root_page_ref stays INVALID_REF, insert() takes
// the "not the primary" branch, and loads a segment header from an invalid page
// -> InnoDB aborts (fil0fil.cc invalid page access). This is the single-store
// base-column case (one spec, one segment), which is what the SVECTOR column
// uses; it never touches a level>=1 store, so the original test above did not
// catch it.
void test_insert_after_reload_uses_primary_segment() {
  install_fake_abi();

  char err[512] = {};
  constexpr uint16_t kColLen = 16;

  Column::StorageRef storage_ref;
  {
    svector::MultiColumnStore mcs;
    std::vector<svector::Storage_spec> specs{{kColLen, "SVECTOR"}};
    bool failed = mcs.create(/*space_ref=*/1, /*trx_ref=*/1, specs,
                             /*num_segments=*/1, err, sizeof(err));
    assert(!failed && "create (single base-column store) should succeed");
    // Deliberately do NOT insert here: create() formats only the root page, no
    // data page. That way the FIRST insert after reload takes the pessimistic
    // "allocate a new data page" path -- the one that reads the segment header
    // and hits the bug. (An insert here would allocate the data page, so the
    // post-reload insert would reuse it and skip the segment path, masking the
    // bug -- which is exactly why ALTER/readme_examples, not the vector_insert
    // single-session tests, are what crashed in CI.)
    storage_ref = mcs.m_ref;
  }

  // Reopen from the persisted ref (fake pages survive in the shared std::map),
  // as if the table were closed and reopened.
  svector::MultiColumnStore reopened;
  std::vector<svector::Storage_spec> specs{{0, ""}}; // ColumnStorage::load form
  bool failed = reopened.load(storage_ref, specs, err, sizeof(err));
  assert(!failed && "load (reopen) should succeed");

  // First insert AFTER reload -> allocates the first data page -> reads the
  // segment header. Pre-fix m_primary_root_page_ref == INVALID_REF, so this
  // took the "not the primary" branch and loaded a segment from an invalid
  // page (InnoDB: fil0fil.cc invalid page access; fake harness: load error).
  std::vector<unsigned char> value2(kColLen, 0x2);
  Column::Data col_data2{value2.data(), kColLen};
  Column::Ref col_ref2 = Column::EMPTY_REF;
  vsql::preview_storage::MtrCtx mtr_ctx;
  auto mtr = mtr_ctx.start();
  failed = reopened.m_stores[0].insert(mtr, /*trx_ref=*/1, col_data2, col_ref2,
                                       err, sizeof(err));
  mtr_ctx.commit();
  assert(!failed && "insert after reload should succeed (primary segment "
                    "restored by load())");
}

// -------------------------------------------------------------------------
// Purge / delete-mark ownership tests.
//
// A record carries two trx refs: the inserting trx (trx_ref) and, while it is
// delete marked, the deleting trx (delete_trx_ref). DataPage::is_purgeable
// compares the delete trx ref for a delete-marked record and the insert trx
// ref otherwise. These tests cover the flows that exist in practice:
//   - insert rollback          -> purge(inserter) on an unmarked record
//   - purge after a committed delete -> purge(deleter) on a marked record
//   - delete rollback          -> undelete clears the delete trx ref
//   - insert + delete in one trx, then rollback
// -------------------------------------------------------------------------

constexpr uint16_t kPurgeColLen = 16;
constexpr Segment::TrxRef kTrxA = 10;
constexpr Segment::TrxRef kTrxB = 20;

// One single-column store backed by the fake ABI.
struct PurgeFixture {
  svector::MultiColumnStore mcs;
  char err[512] = {};

  PurgeFixture() {
    install_fake_abi();
    std::vector<svector::Storage_spec> specs{{kPurgeColLen, "SVECTOR"}};
    bool failed = mcs.create(/*space_ref=*/1, /*trx_ref=*/1, specs,
                             /*num_segments=*/1, err, sizeof(err));
    assert(!failed && "create should succeed");
  }

  svector::ColumnStore &store() { return mcs.m_stores[0]; }

  Column::Ref insert(Segment::TrxRef trx) {
    std::vector<unsigned char> value(kPurgeColLen, 0x5);
    Column::Data data{value.data(), kPurgeColLen};
    Column::Ref ref = Column::EMPTY_REF;
    vsql::preview_storage::MtrCtx mtr_ctx;
    auto mtr = mtr_ctx.start();
    bool failed = store().insert(mtr, trx, data, ref, err, sizeof(err));
    mtr_ctx.commit();
    assert(!failed && "insert should succeed");
    return ref;
  }

  void mark_delete(Segment::TrxRef trx, Column::Ref ref, bool delete_mark) {
    vsql::preview_storage::MtrCtx mtr_ctx;
    auto mtr = mtr_ctx.start();
    bool failed =
        store().mark_delete(mtr, trx, ref, delete_mark, err, sizeof(err));
    mtr_ctx.commit();
    assert(!failed && "mark_delete should succeed");
  }

  bool is_purgeable(Segment::TrxRef trx, Column::Ref ref) {
    vsql::preview_storage::MtrCtx mtr_ctx;
    auto mtr = mtr_ctx.start();
    bool purgeable = false;
    bool failed =
        store().is_purgeable(mtr, trx, ref, purgeable, err, sizeof(err));
    mtr_ctx.commit();
    assert(!failed && "is_purgeable should succeed");
    return purgeable;
  }

  void purge(Segment::TrxRef trx, Column::Ref ref) {
    vsql::preview_storage::MtrCtx mtr_ctx;
    auto mtr = mtr_ctx.start();
    bool failed = store().purge(mtr, trx, ref, err, sizeof(err));
    mtr_ctx.commit();
    assert(!failed && "purge should not error");
  }

  // Returns true if the record is still readable (slot not free) and reports
  // its trx refs.
  bool fetch(Column::Ref ref, Segment::TrxRef &trx,
             Segment::TrxRef &delete_trx) {
    vsql::preview_storage::MtrCtx mtr_ctx;
    auto mtr = mtr_ctx.start();
    Column::Data data{};
    bool failed = store().fetch(mtr, ref, /*for_update=*/false, data, trx,
                                delete_trx, err, sizeof(err));
    mtr_ctx.commit();
    return !failed;
  }
};

// 1. Insert rollback: the inserting trx purges its own unmarked record.
void test_purge_insert_rollback() {
  PurgeFixture f;
  Column::Ref ref = f.insert(kTrxA);

  // Another trx must not be able to purge an unmarked record it did not
  // insert; the inserter can.
  assert(!f.is_purgeable(kTrxB, ref));
  assert(f.is_purgeable(kTrxA, ref));

  f.purge(kTrxB, ref);
  Segment::TrxRef trx, del_trx;
  assert(f.fetch(ref, trx, del_trx) && "purge by non-owner must be a no-op");

  f.purge(kTrxA, ref);
  assert(!f.fetch(ref, trx, del_trx) && "slot should be free after rollback");
}

// 2. Committed insert (A), delete by B, then purge by B. The record keeps A's
// insert ref and gains B as delete ref; B's purge must free it. If
// is_purgeable compared the insert ref here, B's purge would silently fail and
// the slot would leak.
void test_purge_delete_marked_by_deleting_trx() {
  PurgeFixture f;
  Column::Ref ref = f.insert(kTrxA);
  f.mark_delete(kTrxB, ref, /*delete_mark=*/true);

  Segment::TrxRef trx, del_trx;
  assert(f.fetch(ref, trx, del_trx));
  assert(trx == kTrxA && "insert trx ref must be kept on delete mark");
  assert(del_trx == kTrxB && "delete trx ref must be the deleter");

  assert(f.is_purgeable(kTrxB, ref));
  // Defensive contract check: the insert trx does not own a delete-marked
  // record. Not reachable from a committed insert in practice (its undo is
  // discarded), but is_purgeable must key on the delete trx ref.
  assert(!f.is_purgeable(kTrxA, ref));
  f.purge(kTrxA, ref);
  assert(f.fetch(ref, trx, del_trx) && "purge by inserter must be a no-op");

  f.purge(kTrxB, ref);
  assert(!f.fetch(ref, trx, del_trx) && "slot should be free after purge");
}

// 3. Delete rollback: undelete clears the delete trx ref and keeps the insert
// ref. The record is then no longer owned by the deleter for purge.
void test_undelete_clears_delete_trx_ref() {
  PurgeFixture f;
  Column::Ref ref = f.insert(kTrxA);
  f.mark_delete(kTrxB, ref, true);
  f.mark_delete(kTrxB, ref, false);

  Segment::TrxRef trx, del_trx;
  assert(f.fetch(ref, trx, del_trx));
  assert(trx == kTrxA && "insert trx ref must survive delete + undelete");
  assert(del_trx == Page::EMPTY_TRX_ID && "delete trx ref must be cleared");

  assert(!f.is_purgeable(kTrxB, ref));
  assert(f.is_purgeable(kTrxA, ref));
}

// 4. One trx inserts and deletes the same record, then rolls back. Both refs
// equal A, so the choice of field must not break the equal case.
void test_purge_insert_and_delete_same_trx() {
  PurgeFixture f;
  Column::Ref ref = f.insert(kTrxA);
  f.mark_delete(kTrxA, ref, true);

  Segment::TrxRef trx, del_trx;
  assert(f.fetch(ref, trx, del_trx));
  assert(trx == kTrxA && del_trx == kTrxA);

  assert(f.is_purgeable(kTrxA, ref));
  assert(!f.is_purgeable(kTrxB, ref));

  f.purge(kTrxA, ref);
  assert(!f.fetch(ref, trx, del_trx) && "slot should be free after purge");
}

} // namespace

int main() {
  test_insert_into_level1_store_hits_segment_bug();
  test_insert_after_reload_uses_primary_segment();
  test_purge_insert_rollback();
  test_purge_delete_marked_by_deleting_trx();
  test_undelete_clears_delete_trx_ref();
  test_purge_insert_and_delete_same_trx();
  std::printf("All storage tests passed.\n");
  return 0;
}
