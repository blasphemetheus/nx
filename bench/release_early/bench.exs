# Memory and time of the gradient of chains of checkpointed blocks, plain and
# checkpointed, with and without EXLA.Defn.ReleaseEarly. Each block is two
# dense layers. CHECKPOINT names the function the branch has
# (recompute_checkpoint or grad_checkpoint), BENCH_CLIENT the client.
#
#     cd exla && CHECKPOINT=recompute_checkpoint BENCH_CLIENT=cuda \
#       XLA_FLAGS=--xla_gpu_autotune_level=0 mix run ../bench/release_early/bench.exs
defmodule EarlyBench do
  import Nx.Defn

  defn relu_pair(x, w1, w2), do: x |> Nx.dot(w1) |> Nx.max(0) |> Nx.dot(w2) |> Nx.max(0)

  defn gelu(x), do: x * 0.5 * (1 + Nx.erf(x / Nx.sqrt(2.0)))
  defn gelu_pair(x, w1, w2), do: x |> Nx.dot(w1) |> gelu() |> Nx.dot(w2) |> gelu()

  defn tanh_residual(x, w1, w2), do: x + Nx.tanh(Nx.dot(Nx.tanh(Nx.dot(x, w1)), w2))

  deftransform chain(ws, x, opts \\ []) do
    kind = opts[:kind]
    checkpoint = String.to_atom(System.fetch_env!("CHECKPOINT"))

    Enum.reduce(0..(opts[:blocks] - 1), x, fn i, x ->
      apply(Nx.Defn.Kernel, checkpoint, [
        [x, ws],
        fn x, ws -> block(kind, x, ws[2 * i], ws[2 * i + 1]) end
      ])
    end)
    |> Nx.sum()
  end

  deftransform chain_plain(ws, x, opts \\ []) do
    kind = opts[:kind]

    Enum.reduce(0..(opts[:blocks] - 1), x, fn i, x -> block(kind, x, ws[2 * i], ws[2 * i + 1]) end)
    |> Nx.sum()
  end

  deftransformp block(kind, x, w1, w2) do
    case kind do
      :relu -> relu_pair(x, w1, w2)
      :gelu -> gelu_pair(x, w1, w2)
      :residual -> tanh_residual(x, w1, w2)
    end
  end
end

count = fn hlo, needle -> hlo |> String.split(needle) |> length() |> Kernel.-(1) end
checkpoint = System.fetch_env!("CHECKPOINT")
client = System.get_env("BENCH_CLIENT", "host")

report = fn name, fun, args, options ->
  executable = EXLA.to_executable(fun, args, options)
  %{temp_size_in_bytes: temp} = EXLA.Executable.memory_stats(executable)
  hlo = EXLA.Executable.optimized_hlo(executable)
  jitted = EXLA.jit(fun, options)
  sum = fn -> apply(jitted, args) |> Nx.sum() |> Nx.to_number() end
  value = sum.()
  times = for _ <- 1..9, do: elem(:timer.tc(sum), 0)
  ms = Enum.at(Enum.sort(times), 4) / 1000
  dots = count.(hlo, " dot(") + count.(hlo, " convolution(")

  IO.puts(
    "EARLY #{client} #{name}: #{Float.round(temp / 1.0e6, 1)} MB, #{Float.round(ms, 1)} ms, dots #{dots}, value #{value}"
  )
end

orders = [
  {"as it is", []},
  {"products", [release_early: [:products]]},
  {"products and outputs", [release_early: [:products, :outputs]]}
]

models =
  case client do
    "cuda" ->
      [
        {:relu, 4, 256, 65536},
        {:relu, 16, 256, 16384},
        {:gelu, 4, 256, 65536},
        {:gelu, 16, 256, 16384},
        {:residual, 8, 256, 32768},
        {:relu, 16, 1024, 32768}
      ]

    _ ->
      [
        {:relu, 4, 256, 16384},
        {:relu, 16, 256, 4096},
        {:gelu, 4, 256, 16384},
        {:gelu, 16, 256, 4096},
        {:residual, 8, 256, 8192},
        {:residual, 16, 512, 8192}
      ]
  end

for {kind, blocks, width, batch} <- models do
  ws = Nx.broadcast(Nx.tensor(0.01, type: :f32), {2 * blocks, width, width})
  x = Nx.broadcast(Nx.tensor(0.5, type: :f32), {batch, width})
  opts = [kind: kind, blocks: blocks]
  label = "#{kind} #{blocks} blocks width #{width} batch #{batch}"

  for {order, options} <- orders do
    report.(
      "#{label} | plain | #{order}",
      fn ws, x -> Nx.Defn.grad(ws, &EarlyBench.chain_plain(&1, x, opts)) end,
      [ws, x],
      options
    )

    report.(
      "#{label} | #{checkpoint} | #{order}",
      fn ws, x -> Nx.Defn.grad(ws, &EarlyBench.chain(&1, x, opts)) end,
      [ws, x],
      options
    )
  end
end
