load("//xla:xla.default.bzl", "xla_cc_binary")

package(
    default_visibility = ["//visibility:private"],
    licenses = ["notice"],
)

xla_cc_binary(
    name = "sched_probe",
    srcs = ["sched_probe.cc"],
    deps = [
        "//xla:shape_util",
        "//xla/hlo/analysis:alias_info",
        "//xla/hlo/analysis:hlo_alias_analysis",
        "//xla/hlo/analysis:hlo_dataflow_analysis",
        "//xla/hlo/ir:dfs_hlo_visitor_with_default",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/parser:hlo_parser",
        "//xla/hlo/transforms/simplifiers:hlo_memory_scheduler",
        "//xla/service:buffer_value",
        "//xla/service/heap_simulator",
        "//xla/service:hlo_value",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)
