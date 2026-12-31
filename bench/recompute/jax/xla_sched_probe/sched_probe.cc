// Usage: sched_probe FILE...
//
// Build: bazel build -c opt //xla/tools/sched_probe:sched_probe
//
// Parses each HLO module text file and prints the peak memory XLA's heap
// simulator reports for the order chosen by each of XLA's memory schedulers
// and by several candidate orderings, with the time each took to choose its
// order. A TSV line per file repeats the peaks and times for scripts, and a
// SIM line gives the time of one heap simulation of each order.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/service/buffer_value.h"
#include "xla/service/heap_simulator/heap_simulator.h"
#include "xla/service/hlo_value.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

bool Ignored(const HloInstruction* hlo) {
  return hlo->opcode() == HloOpcode::kParameter ||
         hlo->opcode() == HloOpcode::kConstant;
}

enum class Candidate {
  // Depth-first, visiting first the operand that depends on the least.
  kSmallestHistory,
  // The same, then running an instruction as soon as its operands exist when
  // it frees more than it creates.
  kSmallestHistoryEager,
  // The list scheduler's order, each instruction delayed until something
  // reads it, then the eager step.
  kListLazyEager,
  // The list scheduler's rule run from the root backwards: the instruction
  // undone next is the one that adds the fewest bytes, counting the values it
  // reads that nothing undone so far reads and taking off the values it
  // defines. Then the eager step.
  kBackwardEager,
};

class CandidateScheduler : public ComputationSchedulerAlgorithm {
 public:
  CandidateScheduler(const AliasInfo* alias_info,
                     const BufferValue::SizeFunction* size_function,
                     Candidate candidate)
      : ComputationSchedulerAlgorithm(alias_info, size_function, {}),
        list_(alias_info, size_function),
        candidate_(candidate) {}

  using ModuleSchedulerAlgorithm::Run;

  absl::StatusOr<HloInstructionSequence> Run(
      HloComputation* computation,
      const HloAliasAnalysis& alias_analysis) const override {
    std::vector<HloInstruction*> order;
    // PROBE_MAPS=1 selects the versions that key their tables by pointer, kept
    // to time against the ones that index vectors by instruction and value id.
    const bool by_id = std::getenv("PROBE_MAPS") == nullptr;
    if (candidate_ == Candidate::kListLazyEager && by_id) {
      auto listed = list_.Run(computation, alias_analysis);
      if (!listed.ok()) return listed.status();
      std::vector<int64_t> position(Slots(computation), 0);
      int64_t next = 0;
      for (HloInstruction* hlo : listed->instructions()) {
        position[hlo->local_id()] = next++;
      }
      auto status = Walk(computation,
                         [&](const HloInstruction* a, const HloInstruction* b) {
                           return position[a->local_id()] <
                                  position[b->local_id()];
                         },
                         &order);
      if (!status.ok()) return status;
    } else if (candidate_ == Candidate::kListLazyEager) {
      auto listed = list_.Run(computation, alias_analysis);
      if (!listed.ok()) return listed.status();
      absl::flat_hash_map<const HloInstruction*, int64_t> position;
      for (HloInstruction* hlo : listed->instructions()) {
        position[hlo] = position.size();
      }
      auto status = Walk(computation,
                         [&](const HloInstruction* a, const HloInstruction* b) {
                           return position.at(a) < position.at(b);
                         },
                         &order);
      if (!status.ok()) return status;
    } else if (candidate_ == Candidate::kBackwardEager) {
      order = by_id ? BackwardById(computation, alias_analysis)
                    : Backward(computation, alias_analysis);
    } else {
      auto status = SmallestHistoryFirst(computation, alias_analysis, &order);
      if (!status.ok()) return status;
    }
    if (candidate_ != Candidate::kSmallestHistory) {
      order = by_id ? EagerById(computation, alias_analysis, order)
                    : Eager(computation, alias_analysis, order);
    }
    return HloInstructionSequence(order);
  }

 private:
  // One more than the largest instruction id in the computation.
  static int64_t Slots(HloComputation* computation) {
    int64_t slots = 0;
    for (const HloInstruction* hlo : computation->instructions()) {
      slots = std::max<int64_t>(slots, hlo->local_id() + 1);
    }
    return slots;
  }

  // One more than the largest value id in the module.
  static int64_t ValueSlots(const HloDataflowAnalysis& dataflow) {
    int64_t slots = 0;
    for (const HloValue* value : dataflow.values()) {
      slots = std::max<int64_t>(slots, value->id() + 1);
    }
    return slots;
  }

  // Backward() with every table a vector indexed by instruction or value id.
  std::vector<HloInstruction*> BackwardById(
      HloComputation* computation,
      const HloAliasAnalysis& alias_analysis) const {
    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    const int64_t slots = Slots(computation);
    const int64_t value_slots = ValueSlots(dataflow);
    std::vector<int64_t> index(slots, 0), waiting(slots, 0), cost(slots, 0);
    std::vector<char> queued(slots, 0), live(value_slots, 0);
    std::vector<std::vector<const HloValue*>> reads(slots), defines(slots);
    std::vector<std::vector<HloInstruction*>> touches(value_slots);
    std::vector<int64_t> seen(value_slots, -1), bytes(value_slots, 0);
    std::vector<HloInstruction*> ready;
    int64_t next = 0;
    for (HloInstruction* hlo : post_order) {
      const int64_t id = hlo->local_id();
      index[id] = next++;
      int64_t after = hlo->users().size();
      for (const HloInstruction* successor : hlo->control_successors()) {
        if (std::find(hlo->users().begin(), hlo->users().end(), successor) ==
            hlo->users().end()) {
          ++after;
        }
      }
      waiting[id] = after;
      if (after == 0) ready.push_back(hlo);
      for (const HloInstruction* operand : hlo->operands()) {
        const HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
        for (const HloValue* value : value_set.values()) {
          if (Ignored(value->defining_instruction())) continue;
          if (seen[value->id()] == id) continue;
          seen[value->id()] = id;
          bytes[value->id()] = (*size_function_)(*value);
          reads[id].push_back(value);
          touches[value->id()].push_back(hlo);
        }
      }
      if (Ignored(hlo)) continue;
      const HloValueSet value_set = dataflow.GetFlattenedValueSet(hlo);
      for (const HloValue* value : value_set.values()) {
        if (value->defining_instruction() != hlo) continue;
        bytes[value->id()] = (*size_function_)(*value);
        defines[id].push_back(value);
        touches[value->id()].push_back(hlo);
      }
    }
    const HloValueSet root_values =
        dataflow.GetFlattenedValueSet(computation->root_instruction());
    for (const HloValue* value : root_values.values()) live[value->id()] = 1;

    using Entry = std::tuple<int64_t, int64_t, HloInstruction*>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    auto push = [&](HloInstruction* candidate) {
      const int64_t id = candidate->local_id();
      int64_t added = 0;
      for (const HloValue* value : reads[id]) {
        if (!live[value->id()]) added += bytes[value->id()];
      }
      for (const HloValue* value : defines[id]) {
        if (live[value->id()]) added -= bytes[value->id()];
      }
      if (queued[id] && cost[id] == added) return;
      queued[id] = 1;
      cost[id] = added;
      queue.emplace(added, -index[id], candidate);
    };
    auto changed = [&](const HloValue* value) {
      for (HloInstruction* candidate : touches[value->id()]) {
        if (queued[candidate->local_id()]) push(candidate);
      }
    };
    for (HloInstruction* hlo : ready) push(hlo);

    std::vector<HloInstruction*> undone, before;
    undone.reserve(post_order.size());
    while (!queue.empty()) {
      auto [added, negative_index, hlo] = queue.top();
      queue.pop();
      const int64_t id = hlo->local_id();
      if (!queued[id] || cost[id] != added) continue;
      queued[id] = 0;
      undone.push_back(hlo);
      for (const HloValue* value : reads[id]) {
        if (!live[value->id()]) {
          live[value->id()] = 1;
          changed(value);
        }
      }
      for (const HloValue* value : defines[id]) {
        if (live[value->id()]) {
          live[value->id()] = 0;
          changed(value);
        }
      }
      before.assign(hlo->operands().begin(), hlo->operands().end());
      for (HloInstruction* predecessor : hlo->control_predecessors()) {
        before.push_back(predecessor);
      }
      std::sort(before.begin(), before.end(),
                [&](const HloInstruction* a, const HloInstruction* b) {
                  return index[a->local_id()] < index[b->local_id()];
                });
      before.erase(std::unique(before.begin(), before.end()), before.end());
      for (HloInstruction* operand : before) {
        if (--waiting[operand->local_id()] == 0) push(operand);
      }
    }
    std::reverse(undone.begin(), undone.end());
    return undone;
  }

  // Eager() with every table a vector indexed by instruction or value id, and
  // the bytes an instruction defines worked out once.
  std::vector<HloInstruction*> EagerById(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      const std::vector<HloInstruction*>& order) const {
    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    const int64_t slots = Slots(computation);
    const int64_t value_slots = ValueSlots(dataflow);
    std::vector<std::vector<const HloValue*>> uses(slots);
    std::vector<int64_t> unscheduled(value_slots, 0), seen(value_slots, -1);
    std::vector<int64_t> bytes(value_slots, 0), defined(slots, 0);
    std::vector<char> placed(slots, 0);
    for (HloInstruction* hlo : order) {
      const int64_t id = hlo->local_id();
      defined[id] = Defined(hlo, alias_analysis);
      for (const HloInstruction* operand : hlo->operands()) {
        const HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
        for (const HloValue* value : value_set.values()) {
          if (Ignored(value->defining_instruction())) continue;
          if (seen[value->id()] == id) continue;
          seen[value->id()] = id;
          bytes[value->id()] = (*size_function_)(*value);
          uses[id].push_back(value);
          ++unscheduled[value->id()];
        }
      }
    }
    HloInstruction* root = computation->root_instruction();
    const HloValueSet root_values = dataflow.GetFlattenedValueSet(root);
    for (const HloValue* value : root_values.values()) {
      ++unscheduled[value->id()];
    }

    std::vector<HloInstruction*> result;
    result.reserve(order.size());
    auto ready = [&](const HloInstruction* hlo) {
      if (placed[hlo->local_id()] || hlo == root) return false;
      for (const HloInstruction* operand : hlo->operands()) {
        if (!placed[operand->local_id()]) return false;
      }
      for (const HloInstruction* before : hlo->control_predecessors()) {
        if (!placed[before->local_id()]) return false;
      }
      return true;
    };
    auto worthwhile = [&](const HloInstruction* hlo) {
      const int64_t id = hlo->local_id();
      if (defined[id] == 0) return true;
      int64_t freed = 0;
      for (const HloValue* value : uses[id]) {
        if (unscheduled[value->id()] == 1) freed += bytes[value->id()];
      }
      return freed > defined[id];
    };
    std::function<void(HloInstruction*)> place = [&](HloInstruction* hlo) {
      placed[hlo->local_id()] = 1;
      result.push_back(hlo);
      for (const HloValue* value : uses[hlo->local_id()]) {
        --unscheduled[value->id()];
      }
      std::vector<HloInstruction*> nearby(hlo->users().begin(),
                                          hlo->users().end());
      for (HloInstruction* after : hlo->control_successors()) {
        nearby.push_back(after);
      }
      for (HloInstruction* operand : hlo->operands()) {
        for (HloInstruction* user : operand->users()) nearby.push_back(user);
      }
      for (HloInstruction* candidate : nearby) {
        if (ready(candidate) && worthwhile(candidate)) place(candidate);
      }
    };
    for (HloInstruction* hlo : order) {
      if (!placed[hlo->local_id()]) place(hlo);
    }
    return result;
  }

  static absl::Status Walk(HloComputation* computation,
                           const HloInstruction::CompareFunction& compare,
                           std::vector<HloInstruction*>* order) {
    FunctionVisitor visitor([order](HloInstruction* hlo) {
      order->push_back(hlo);
      return absl::OkStatus();
    });
    visitor.ReserveVisitStates(computation->instruction_count());
    return computation->AcceptWithOperandOrder(&visitor, compare);
  }

  int64_t Defined(const HloInstruction* hlo,
                  const HloAliasAnalysis& alias_analysis) const {
    if (Ignored(hlo)) return 0;
    int64_t bytes = 0;
    const HloValueSet value_set =
        alias_analysis.dataflow_analysis().GetFlattenedValueSet(hlo);
    for (const HloValue* value : value_set.values()) {
      if (value->defining_instruction() == hlo) {
        bytes += (*size_function_)(*value);
      }
    }
    return bytes;
  }

  // The history of an instruction is the set of instructions it depends on,
  // itself included. Operands are compared by the extra readers in their
  // history, then by its bytes, smallest first.
  absl::Status SmallestHistoryFirst(HloComputation* computation,
                                    const HloAliasAnalysis& alias_analysis,
                                    std::vector<HloInstruction*>* order) const {
    std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    const size_t count = post_order.size();
    const size_t words = (count + 63) / 64;
    absl::flat_hash_map<const HloInstruction*, size_t> index;
    std::vector<int64_t> readers(count), bytes(count);
    for (size_t i = 0; i < count; ++i) {
      const HloInstruction* hlo = post_order[i];
      index[hlo] = i;
      readers[i] = hlo->users().empty() ? 0 : hlo->users().size() - 1;
      bytes[i] = Defined(hlo, alias_analysis);
    }
    std::vector<std::vector<uint64_t>> history(
        count, std::vector<uint64_t>(words, 0));
    struct Key {
      int64_t readers = 0;
      int64_t bytes = 0;
    };
    absl::flat_hash_map<const HloInstruction*, Key> keys;
    for (size_t i = 0; i < count; ++i) {
      const HloInstruction* hlo = post_order[i];
      std::vector<uint64_t>& mine = history[i];
      mine[i / 64] |= uint64_t{1} << (i % 64);
      auto merge = [&](const HloInstruction* other) {
        const std::vector<uint64_t>& theirs = history[index.at(other)];
        for (size_t w = 0; w < words; ++w) mine[w] |= theirs[w];
      };
      for (const HloInstruction* operand : hlo->operands()) merge(operand);
      for (const HloInstruction* before : hlo->control_predecessors()) {
        merge(before);
      }
      Key key;
      for (size_t j = 0; j <= i; ++j) {
        if (mine[j / 64] >> (j % 64) & 1) {
          key.readers += readers[j];
          key.bytes += bytes[j];
        }
      }
      keys[hlo] = key;
    }
    return Walk(computation,
                [&keys](const HloInstruction* a, const HloInstruction* b) {
                  const Key& key_a = keys.at(a);
                  const Key& key_b = keys.at(b);
                  if (key_a.readers != key_b.readers) {
                    return key_a.readers < key_b.readers;
                  }
                  if (key_a.bytes != key_b.bytes) {
                    return key_a.bytes < key_b.bytes;
                  }
                  return a->name() < b->name();
                },
                order);
  }

  std::vector<HloInstruction*> Backward(
      HloComputation* computation,
      const HloAliasAnalysis& alias_analysis) const {
    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    absl::flat_hash_map<const HloInstruction*, int64_t> index, waiting;
    absl::flat_hash_map<const HloInstruction*, std::vector<const HloValue*>>
        reads, defines;
    std::vector<HloInstruction*> ready;
    for (HloInstruction* hlo : post_order) {
      index[hlo] = index.size();
      absl::flat_hash_set<const HloInstruction*> after(hlo->users().begin(),
                                                       hlo->users().end());
      for (const HloInstruction* successor : hlo->control_successors()) {
        after.insert(successor);
      }
      waiting[hlo] = after.size();
      if (waiting[hlo] == 0) ready.push_back(hlo);
      absl::flat_hash_set<const HloValue*> seen;
      for (const HloInstruction* operand : hlo->operands()) {
        const HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
        for (const HloValue* value : value_set.values()) {
          if (Ignored(value->defining_instruction())) continue;
          if (seen.insert(value).second) reads[hlo].push_back(value);
        }
      }
      if (Ignored(hlo)) continue;
      const HloValueSet value_set = dataflow.GetFlattenedValueSet(hlo);
      for (const HloValue* value : value_set.values()) {
        if (value->defining_instruction() == hlo) defines[hlo].push_back(value);
      }
    }
    absl::flat_hash_set<const HloValue*> live;
    const HloValueSet root_values =
        dataflow.GetFlattenedValueSet(computation->root_instruction());
    for (const HloValue* value : root_values.values()) live.insert(value);

    // The instructions whose cost depends on a value: its readers and the
    // instruction that defines it.
    absl::flat_hash_map<const HloValue*, std::vector<HloInstruction*>> touches;
    for (HloInstruction* hlo : post_order) {
      for (const HloValue* value : reads[hlo]) touches[value].push_back(hlo);
      for (const HloValue* value : defines[hlo]) touches[value].push_back(hlo);
    }

    // A ready instruction has one current cost. The queue may also hold
    // entries with an earlier cost, which are skipped when they come out.
    using Entry = std::tuple<int64_t, int64_t, HloInstruction*>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    absl::flat_hash_map<const HloInstruction*, int64_t> cost;
    auto push = [&](HloInstruction* candidate) {
      int64_t added = 0;
      for (const HloValue* value : reads[candidate]) {
        if (!live.contains(value)) added += (*size_function_)(*value);
      }
      for (const HloValue* value : defines[candidate]) {
        if (live.contains(value)) added -= (*size_function_)(*value);
      }
      auto found = cost.find(candidate);
      if (found != cost.end() && found->second == added) return;
      cost[candidate] = added;
      queue.emplace(added, -index.at(candidate), candidate);
    };
    auto changed = [&](const HloValue* value) {
      auto found = touches.find(value);
      if (found == touches.end()) return;
      for (HloInstruction* candidate : found->second) {
        if (cost.contains(candidate)) push(candidate);
      }
    };
    for (HloInstruction* hlo : ready) push(hlo);

    std::vector<HloInstruction*> undone;
    undone.reserve(post_order.size());
    while (!queue.empty()) {
      auto [added, negative_index, hlo] = queue.top();
      queue.pop();
      auto found = cost.find(hlo);
      if (found == cost.end() || found->second != added) continue;
      cost.erase(found);
      undone.push_back(hlo);
      for (const HloValue* value : reads[hlo]) {
        if (live.insert(value).second) changed(value);
      }
      for (const HloValue* value : defines[hlo]) {
        if (live.erase(value) > 0) changed(value);
      }
      absl::flat_hash_set<HloInstruction*> before(hlo->operands().begin(),
                                                  hlo->operands().end());
      for (HloInstruction* predecessor : hlo->control_predecessors()) {
        before.insert(predecessor);
      }
      std::vector<HloInstruction*> sorted(before.begin(), before.end());
      std::sort(sorted.begin(), sorted.end(),
                [&](const HloInstruction* a, const HloInstruction* b) {
                  return index.at(a) < index.at(b);
                });
      for (HloInstruction* operand : sorted) {
        if (--waiting[operand] == 0) push(operand);
      }
    }
    std::reverse(undone.begin(), undone.end());
    return undone;
  }

  std::vector<HloInstruction*> Eager(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      const std::vector<HloInstruction*>& order) const {
    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    absl::flat_hash_map<const HloInstruction*, std::vector<const HloValue*>>
        uses;
    absl::flat_hash_map<const HloValue*, int64_t> unscheduled;
    for (HloInstruction* hlo : order) {
      absl::flat_hash_set<const HloValue*> seen;
      std::vector<const HloValue*>& mine = uses[hlo];
      for (const HloInstruction* operand : hlo->operands()) {
        const HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
        for (const HloValue* value : value_set.values()) {
          if (Ignored(value->defining_instruction())) continue;
          if (seen.insert(value).second) {
            mine.push_back(value);
            ++unscheduled[value];
          }
        }
      }
    }
    HloInstruction* root = computation->root_instruction();
    const HloValueSet root_values = dataflow.GetFlattenedValueSet(root);
    for (const HloValue* value : root_values.values()) {
      ++unscheduled[value];
    }

    absl::flat_hash_set<const HloInstruction*> placed;
    std::vector<HloInstruction*> result;
    result.reserve(order.size());
    auto ready = [&](const HloInstruction* hlo) {
      if (placed.contains(hlo) || hlo == root) return false;
      for (const HloInstruction* operand : hlo->operands()) {
        if (!placed.contains(operand)) return false;
      }
      for (const HloInstruction* before : hlo->control_predecessors()) {
        if (!placed.contains(before)) return false;
      }
      return true;
    };
    auto worthwhile = [&](const HloInstruction* hlo) {
      int64_t defined = Defined(hlo, alias_analysis);
      if (defined == 0) return true;
      int64_t freed = 0;
      for (const HloValue* value : uses.at(hlo)) {
        if (unscheduled.at(value) == 1) freed += (*size_function_)(*value);
      }
      return freed > defined;
    };
    std::function<void(HloInstruction*)> place = [&](HloInstruction* hlo) {
      placed.insert(hlo);
      result.push_back(hlo);
      for (const HloValue* value : uses.at(hlo)) --unscheduled[value];
      std::vector<HloInstruction*> nearby(hlo->users().begin(),
                                          hlo->users().end());
      for (HloInstruction* after : hlo->control_successors()) {
        nearby.push_back(after);
      }
      for (HloInstruction* operand : hlo->operands()) {
        for (HloInstruction* user : operand->users()) nearby.push_back(user);
      }
      for (HloInstruction* candidate : nearby) {
        if (ready(candidate) && worthwhile(candidate)) place(candidate);
      }
    };
    for (HloInstruction* hlo : order) {
      if (!placed.contains(hlo)) place(hlo);
    }
    return result;
  }

  ListMemoryScheduler list_;
  Candidate candidate_;
};

// Starts from the cheapest of XLA's three orders (and, when asked, of the
// list-lazy-eager order too), then tries for each instruction in turn running
// it right after its last operand or right before its first reader, and keeps
// a move when the heap simulator reports a lower peak. Stops after three
// sweeps or a sweep without a gain. Programs with more than `sample`
// candidates try a fixed random sample of them in each sweep.
class LocalSearchScheduler : public ComputationSchedulerAlgorithm {
 public:
  LocalSearchScheduler(const AliasInfo* alias_info,
                       const BufferValue::SizeFunction* size_function,
                       bool with_candidate, size_t sample,
                       bool repair = false)
      : ComputationSchedulerAlgorithm(alias_info, size_function, {}),
        list_(alias_info, size_function),
        dfs_(alias_info, size_function),
        post_order_(alias_info, size_function),
        candidate_(alias_info, size_function, Candidate::kListLazyEager),
        backward_(alias_info, size_function, Candidate::kBackwardEager),
        with_candidate_(with_candidate),
        sample_(sample),
        repair_(repair) {}

  using ModuleSchedulerAlgorithm::Run;

  absl::StatusOr<HloInstructionSequence> Run(
      HloComputation* computation,
      const HloAliasAnalysis& alias_analysis) const override {
    std::vector<const ComputationSchedulerAlgorithm*> starts = {&list_, &dfs_,
                                                                &post_order_};
    if (with_candidate_) starts.push_back(&candidate_);
    if (repair_) starts.push_back(&backward_);
    std::vector<HloInstruction*> order;
    int64_t best = -1;
    for (const ComputationSchedulerAlgorithm* start : starts) {
      auto sequence = start->Run(computation, alias_analysis);
      if (!sequence.ok()) return sequence.status();
      auto peak = Score(*computation, sequence->instructions(), alias_analysis);
      if (!peak.ok()) return peak.status();
      if (best < 0 || *peak < best) {
        best = *peak;
        order = sequence->instructions();
      }
    }

    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    std::vector<HloInstruction*> movable;
    for (HloInstruction* hlo : order) {
      if (Ignored(hlo) || hlo->opcode() == HloOpcode::kTuple ||
          hlo == computation->root_instruction()) {
        continue;
      }
      const HloValueSet value_set = dataflow.GetFlattenedValueSet(hlo);
      for (const HloValue* value : value_set.values()) {
        if (value->defining_instruction() == hlo &&
            (*size_function_)(*value) > 0) {
          movable.push_back(hlo);
          break;
        }
      }
    }

    if (repair_) {
      return Repair(computation, alias_analysis, std::move(order), best);
    }

    std::mt19937 generator(301);
    for (int sweep = 0; sweep < sweeps_; ++sweep) {
      std::vector<HloInstruction*> chosen = movable;
      if (chosen.size() > sample_) {
        std::shuffle(chosen.begin(), chosen.end(), generator);
        chosen.resize(sample_);
      }
      const int64_t before = best;
      for (HloInstruction* hlo : chosen) {
        for (bool early : {true, false}) {
          std::vector<HloInstruction*> moved = Move(order, hlo, early);
          if (moved.empty()) continue;
          auto peak = Score(*computation, moved, alias_analysis);
          if (!peak.ok()) return peak.status();
          if (*peak < best) {
            best = *peak;
            order = std::move(moved);
          }
        }
      }
      if (best >= before) break;
    }
    return HloInstructionSequence(order);
  }

 private:
  absl::StatusOr<int64_t> Score(const HloComputation& computation,
                                const std::vector<HloInstruction*>& order,
                                const HloAliasAnalysis& alias_analysis) const {
    return HeapSimulator::MinimumMemoryForComputation(
        computation, HloInstructionSequence(order), alias_analysis,
        alias_info_, size_function_);
  }

  // Peak repair. Finds the step where the most bytes are alive and the
  // sixteen largest values alive there. For each it tries running the value's
  // last reader, with whatever that reader still needs, at the peak step, and
  // creating the value just before its first reader. The move that lowers the
  // heap simulator's peak most is kept, for at most twenty rounds.
  absl::StatusOr<HloInstructionSequence> Repair(
      HloComputation* computation, const HloAliasAnalysis& alias_analysis,
      std::vector<HloInstruction*> order, int64_t best) const {
    const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
    struct Life {
      int64_t bytes;
      size_t defined;
      size_t last;
    };
    for (int round = 0; round < 20; ++round) {
      const size_t count = order.size();
      absl::flat_hash_map<const HloValue*, Life> lives;
      for (size_t i = 0; i < count; ++i) {
        HloInstruction* hlo = order[i];
        for (const HloInstruction* operand : hlo->operands()) {
          const HloValueSet value_set = dataflow.GetFlattenedValueSet(operand);
          for (const HloValue* value : value_set.values()) {
            auto found = lives.find(value);
            if (found != lives.end()) found->second.last = i;
          }
        }
        if (Ignored(hlo)) continue;
        const HloValueSet value_set = dataflow.GetFlattenedValueSet(hlo);
        for (const HloValue* value : value_set.values()) {
          if (value->defining_instruction() == hlo) {
            lives[value] = {(*size_function_)(*value), i, i};
          }
        }
      }
      const HloValueSet root_values =
          dataflow.GetFlattenedValueSet(computation->root_instruction());
      for (const HloValue* value : root_values.values()) {
        auto found = lives.find(value);
        if (found != lives.end()) found->second.last = count;
      }
      std::vector<int64_t> change(count + 2, 0);
      for (const auto& [value, life] : lives) {
        change[life.defined] += life.bytes;
        change[std::min(life.last, count) + 1] -= life.bytes;
      }
      size_t step = 0;
      int64_t alive = 0, most = -1;
      for (size_t i = 0; i < count; ++i) {
        alive += change[i];
        if (alive > most) {
          most = alive;
          step = i;
        }
      }
      std::vector<Life> at_peak;
      for (const auto& [value, life] : lives) {
        if (life.defined <= step && step <= life.last) at_peak.push_back(life);
      }
      std::sort(at_peak.begin(), at_peak.end(),
                [](const Life& a, const Life& b) {
                  return std::tie(b.bytes, a.defined) <
                         std::tie(a.bytes, b.defined);
                });
      if (at_peak.size() > 16) at_peak.resize(16);

      std::vector<HloInstruction*> kept;
      int64_t lowest = best;
      auto attempt = [&](std::vector<HloInstruction*> moved) -> absl::Status {
        if (moved.empty()) return absl::OkStatus();
        auto peak = Score(*computation, moved, alias_analysis);
        if (!peak.ok()) return peak.status();
        if (*peak < lowest) {
          lowest = *peak;
          kept = std::move(moved);
        }
        return absl::OkStatus();
      };
      for (const Life& life : at_peak) {
        if (life.last > step && life.last < count) {
          auto status = attempt(MoveWithOperands(order, order[life.last], step));
          if (!status.ok()) return status;
        }
        if (life.defined < step) {
          auto status = attempt(Move(order, order[life.defined], false));
          if (!status.ok()) return status;
        }
      }
      if (kept.empty()) break;
      order = std::move(kept);
      best = lowest;
    }
    return HloInstructionSequence(order);
  }

  // Returns the order with `hlo`, and those of the instructions it depends
  // on that sit at or after `step`, moved to `step` in their present order.
  static std::vector<HloInstruction*> MoveWithOperands(
      const std::vector<HloInstruction*>& order, HloInstruction* hlo,
      size_t step) {
    absl::flat_hash_map<const HloInstruction*, size_t> position;
    for (size_t i = 0; i < order.size(); ++i) position[order[i]] = i;
    absl::flat_hash_set<const HloInstruction*> block;
    std::vector<HloInstruction*> stack = {hlo};
    while (!stack.empty()) {
      HloInstruction* next = stack.back();
      stack.pop_back();
      if (position.at(next) < step || !block.insert(next).second) continue;
      for (HloInstruction* operand : next->operands()) stack.push_back(operand);
      for (HloInstruction* before : next->control_predecessors()) {
        stack.push_back(before);
      }
    }
    if (block.empty()) return {};
    std::vector<HloInstruction*> moved(order.begin(), order.begin() + step);
    for (size_t i = step; i < order.size(); ++i) {
      if (block.contains(order[i])) moved.push_back(order[i]);
    }
    for (size_t i = step; i < order.size(); ++i) {
      if (!block.contains(order[i])) moved.push_back(order[i]);
    }
    return moved == order ? std::vector<HloInstruction*>() : moved;
  }

  // Returns the order with `hlo` moved, or nothing when it would not move.
  static std::vector<HloInstruction*> Move(
      const std::vector<HloInstruction*>& order, HloInstruction* hlo,
      bool early) {
    absl::flat_hash_map<const HloInstruction*, size_t> position;
    for (size_t i = 0; i < order.size(); ++i) position[order[i]] = i;
    const size_t from = position.at(hlo);
    size_t to;
    if (early) {
      to = 0;
      for (const HloInstruction* operand : hlo->operands()) {
        to = std::max(to, position.at(operand) + 1);
      }
      for (const HloInstruction* before : hlo->control_predecessors()) {
        to = std::max(to, position.at(before) + 1);
      }
    } else {
      size_t first = order.size();
      for (const HloInstruction* user : hlo->users()) {
        first = std::min(first, position.at(user));
      }
      for (const HloInstruction* after : hlo->control_successors()) {
        first = std::min(first, position.at(after));
      }
      if (first == order.size()) return {};
      to = first - 1;
    }
    if (to == from) return {};
    std::vector<HloInstruction*> moved = order;
    moved.erase(moved.begin() + from);
    moved.insert(moved.begin() + to, hlo);
    return moved;
  }

  ListMemoryScheduler list_;
  DFSMemoryScheduler dfs_;
  PostOrderScheduler post_order_;
  CandidateScheduler candidate_;
  CandidateScheduler backward_;
  bool with_candidate_;
  size_t sample_;
  bool repair_;
  // LOCAL_SWEEPS overrides the number of sweeps.
  int sweeps_ = std::getenv("LOCAL_SWEEPS") ? std::atoi(std::getenv("LOCAL_SWEEPS")) : 3;
};

int Probe(const std::string& path) {
  std::ifstream file(path);
  std::stringstream text;
  text << file.rdbuf();
  auto parsed = ParseAndReturnUnverifiedModule(text.str());
  if (!parsed.ok()) {
    std::cout << path << ": " << parsed.status().ToString() << std::endl;
    return 1;
  }
  std::unique_ptr<HloModule> module = std::move(parsed).value();
  // The GPU compiler sizes buffers with 8-byte pointers.
  BufferValue::SizeFunction size_function = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), 8);
  };
  AliasInfo alias_info;
  ListMemoryScheduler list(&alias_info, &size_function);
  DFSMemoryScheduler dfs(&alias_info, &size_function);
  PostOrderScheduler post_order(&alias_info, &size_function);
  CandidateScheduler smallest(&alias_info, &size_function,
                              Candidate::kSmallestHistory);
  CandidateScheduler smallest_eager(&alias_info, &size_function,
                                    Candidate::kSmallestHistoryEager);
  CandidateScheduler list_lazy_eager(&alias_info, &size_function,
                                     Candidate::kListLazyEager);
  // LOCAL_SAMPLE overrides how many instructions a sweep tries.
  const size_t sample =
      std::getenv("LOCAL_SAMPLE") ? std::atoi(std::getenv("LOCAL_SAMPLE")) : 400;
  LocalSearchScheduler local(&alias_info, &size_function, false, sample);
  LocalSearchScheduler local_four(&alias_info, &size_function, true, sample);
  CandidateScheduler backward_eager(&alias_info, &size_function,
                                    Candidate::kBackwardEager);
  LocalSearchScheduler repair_five(&alias_info, &size_function, true, sample,
                                   true);
  std::vector<std::pair<std::string, const ModuleSchedulerAlgorithm*>>
      algorithms = {
          {"list", &list},
          {"dfs", &dfs},
          {"post-order", &post_order},
          {"smallest history first", &smallest},
          {"smallest history first, eager", &smallest_eager},
          {"list, lazy, eager", &list_lazy_eager},
          {"local search from XLA's pick", &local},
          {"local search from the best of four", &local_four},
          {"backward, eager", &backward_eager},
          {"peak repair from the best of five", &repair_five},
      };
  const int64_t count = module->entry_computation()->instruction_count();
  std::cout << path << " (" << count << " instructions)" << std::endl;
  auto analysis = HloAliasAnalysis::Run(module.get(), &alias_info);
  if (!analysis.ok()) {
    std::cout << "  " << analysis.status().ToString() << std::endl;
    return 1;
  }
  std::unique_ptr<HloAliasAnalysis> alias_analysis =
      std::move(analysis).value();
  // No order needs less than the most any one instruction needs while it
  // runs: the values it reads and the values it defines. An order whose peak
  // equals this bound cannot be improved.
  {
    const HloDataflowAnalysis& dataflow = alias_analysis->dataflow_analysis();
    auto start = std::chrono::steady_clock::now();
    int64_t bound = 0;
    for (const HloInstruction* hlo :
         module->entry_computation()->instructions()) {
      if (Ignored(hlo)) continue;
      absl::flat_hash_set<const HloValue*> held;
      const HloValueSet own = dataflow.GetFlattenedValueSet(hlo);
      for (const HloValue* value : own.values()) {
        if (!Ignored(value->defining_instruction())) held.insert(value);
      }
      for (const HloInstruction* operand : hlo->operands()) {
        const HloValueSet read = dataflow.GetFlattenedValueSet(operand);
        for (const HloValue* value : read.values()) {
          if (!Ignored(value->defining_instruction())) held.insert(value);
        }
      }
      int64_t bytes = 0;
      for (const HloValue* value : held) bytes += size_function(*value);
      bound = std::max(bound, bytes);
    }
    double milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
    std::cout << "BOUND\t" << path << "\t" << bound / 1048576.0 << "\t"
              << milliseconds << std::endl;
  }
  // One line per file for scripts: the peaks in MiB, then the milliseconds
  // each algorithm took to choose its order, simulation excluded.
  std::ostringstream peaks, times, simulations;
  for (const auto& [name, algorithm] : algorithms) {
    auto start = std::chrono::steady_clock::now();
    auto ordered = algorithm->Run(module.get(), *alias_analysis, {}, nullptr);
    double milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
    int64_t peak = 0;
    auto schedule = algorithm->Run(module.get(), *alias_analysis, {}, &peak);
    if (!ordered.ok() || !schedule.ok()) {
      std::cout << "  " << name << ": " << schedule.status().ToString()
                << std::endl;
      peaks << "\tfailed";
      times << "\tfailed";
      continue;
    }
    auto verified = schedule->Verify();
    std::cout << "  " << name << ": " << peak / 1048576.0 << " MiB, "
              << milliseconds << " ms"
              << (verified.ok() ? "" : " (schedule does not verify)")
              << std::endl;
    if (verified.ok()) {
      peaks << "\t" << peak / 1048576.0;
    } else {
      peaks << "\tinvalid";
    }
    times << "\t" << milliseconds;
    // PEAK_OF=NAME lists the values alive when the order of that algorithm
    // holds the most: where each is defined, the last instruction that reads
    // it and how far away that is. Buffers shared between values are counted
    // once per value, so the total can exceed the simulator's.
    if (std::getenv("PEAK_OF") && name == std::getenv("PEAK_OF")) {
      const HloDataflowAnalysis& dataflow = alias_analysis->dataflow_analysis();
      const HloComputation* entry = module->entry_computation();
      const auto& order = schedule->sequence(entry).instructions();
      absl::flat_hash_map<const HloValue*, int64_t> born, last;
      absl::flat_hash_map<const HloValue*, const HloInstruction*> reader;
      for (int64_t at = 0; at < static_cast<int64_t>(order.size()); ++at) {
        const HloInstruction* hlo = order[at];
        const HloValueSet defined = dataflow.GetFlattenedValueSet(hlo);
        for (const HloValue* value : defined.values()) {
          if (value->defining_instruction() == hlo && !Ignored(hlo)) {
            born[value] = at;
            last[value] = hlo == entry->root_instruction()
                              ? static_cast<int64_t>(order.size())
                              : at;
          }
        }
        for (const HloInstruction* operand : hlo->operands()) {
          const HloValueSet read = dataflow.GetFlattenedValueSet(operand);
          for (const HloValue* value : read.values()) {
            auto found = last.find(value);
            if (found == last.end()) continue;
            if (hlo == entry->root_instruction()) {
              found->second = order.size();
            } else if (found->second < at) {
              found->second = at;
            }
            reader[value] = hlo;
          }
        }
      }
      // The key XLA's depth-first scheduler sorts the root's operands by: the
      // users beyond the first of everything that leads to an operand, each
      // path counted, capped at the number of instructions.
      {
        // The second key is the bytes of everything that leads to it, capped
        // at the bytes of the instructions visited so far.
        absl::flat_hash_map<const HloInstruction*, int64_t> users, sizes;
        const int64_t cap = entry->instruction_count();
        int64_t so_far = 0;
        for (const HloInstruction* hlo : entry->MakeInstructionPostOrder()) {
          int64_t& count = users[hlo];
          int64_t& bytes = sizes[hlo];
          if (Ignored(hlo)) continue;
          count = hlo->users().empty() ? 0 : hlo->users().size() - 1;
          const HloValueSet defined = dataflow.GetFlattenedValueSet(hlo);
          for (const HloValue* value : defined.values()) {
            if (value->instruction() == hlo) bytes += size_function(*value);
          }
          so_far += bytes;
          absl::flat_hash_set<const HloInstruction*> unique(
              hlo->operands().begin(), hlo->operands().end());
          for (const HloInstruction* operand : unique) {
            count += users.at(operand);
            bytes += sizes.at(operand);
          }
          count = std::min(count, cap);
          bytes = std::min(bytes, so_far);
        }
        for (const HloInstruction* operand :
             entry->root_instruction()->operands()) {
          std::cout << "KEY\t" << operand->name() << "\t" << users.at(operand)
                    << "\t" << cap << "\t" << sizes.at(operand) / 1048576.0
                    << std::endl;
        }
      }
      // The whole order, with the operands of each instruction, for scripts.
      for (int64_t at = 0; at < static_cast<int64_t>(order.size()); ++at) {
        std::cout << "ORDER\t" << at << "\t" << order[at]->name();
        for (const HloInstruction* operand : order[at]->operands()) {
          std::cout << "\t" << operand->name();
        }
        std::cout << std::endl;
      }
      std::vector<int64_t> change(order.size() + 2, 0);
      for (const auto& [value, at] : born) {
        change[at] += size_function(*value);
        change[last[value] + 1] -= size_function(*value);
      }
      int64_t live = 0, most = 0, where = 0;
      for (int64_t at = 0; at < static_cast<int64_t>(order.size()); ++at) {
        live += change[at];
        if (live > most) {
          most = live;
          where = at;
        }
      }
      std::cout << "PEAK\t" << name << "\t" << most / 1048576.0 << " MiB at "
                << where << " of " << order.size() << "\t"
                << order[where]->name() << std::endl;
      std::vector<std::tuple<int64_t, int64_t, const HloValue*>> alive;
      for (const auto& [value, at] : born) {
        if (at <= where && last[value] >= where &&
            size_function(*value) >= 1048576) {
          alive.emplace_back(at, last[value], value);
        }
      }
      std::sort(alive.begin(), alive.end());
      for (const auto& [at, until, value] : alive) {
        const HloInstruction* by = reader.contains(value) ? reader[value] : nullptr;
        std::cout << "LIVE\t" << size_function(*value) / 1048576.0 << "\t" << at
                  << "\t" << until << "\t"
                  << value->defining_instruction()->name() << "\t"
                  << (by ? by->name() : std::string("-")) << std::endl;
      }
    }
    // What XLA pays to compare a candidate: one heap simulation of its order.
    start = std::chrono::steady_clock::now();
    auto simulated = HeapSimulator::MinimumMemoryForModule(
        *ordered, *alias_analysis, &alias_info, &size_function);
    simulations << "\t"
                << std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  }
  std::cout << "TSV\t" << path << "\t" << count << peaks.str() << times.str()
            << std::endl;
  std::cout << "SIM\t" << path << "\t" << count << simulations.str()
            << std::endl;
  return 0;
}

}  // namespace
}  // namespace xla

int main(int argc, char** argv) {
  int failures = 0;
  for (int i = 1; i < argc; ++i) failures += xla::Probe(argv[i]);
  return failures;
}
