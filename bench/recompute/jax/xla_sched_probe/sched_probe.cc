// Usage: sched_probe FILE...
//
// Parses each HLO module text file and prints the peak memory XLA's heap
// simulator reports for the order chosen by each of XLA's memory schedulers
// and by three candidate orderings.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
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
    if (candidate_ == Candidate::kListLazyEager) {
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
    } else {
      auto status = SmallestHistoryFirst(computation, alias_analysis, &order);
      if (!status.ok()) return status;
    }
    if (candidate_ != Candidate::kSmallestHistory) {
      order = Eager(computation, alias_analysis, order);
    }
    return HloInstructionSequence(order);
  }

 private:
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
  std::vector<std::pair<std::string, const ModuleSchedulerAlgorithm*>>
      algorithms = {
          {"list", &list},
          {"dfs", &dfs},
          {"post-order", &post_order},
          {"smallest history first", &smallest},
          {"smallest history first, eager", &smallest_eager},
          {"list, lazy, eager", &list_lazy_eager},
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
  // One line per file for scripts: the peaks in MiB, then the milliseconds
  // each algorithm took to choose its order, simulation excluded.
  std::ostringstream peaks, times;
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
  }
  std::cout << "TSV\t" << path << "\t" << count << peaks.str() << times.str()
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
