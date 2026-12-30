# What `recompute: true` keeps and computes again in a dense model built
# with Axon, with and without a bias, and with the activation as Axon has
# it (an `Nx.block`) or written out. Compiles and does not run.
# Usage: mix run mc_axon_why.exs BATCH
# Env: BENCH_CLIENT (host|cuda), AXON_SOURCE and POLARIS_SOURCE.
Code.require_file("mc_models.exs", __DIR__)

for path <- :code.get_path(), String.ends_with?(List.to_string(path), "consolidated") do
  :code.del_path(path)
end

for protocol <- [Nx.Container, Nx.LazyContainer, Inspect, Enumerable, Collectable, String.Chars] do
  :code.purge(protocol)
  :code.delete(protocol)
end

for source <- ["POLARIS_SOURCE", "AXON_SOURCE"] do
  files = Path.wildcard(Path.join(System.fetch_env!(source), "lib/**/*.ex"))
  Code.put_compiler_option(:ignore_module_conflict, true)
  {:ok, _modules, _warnings} = Kernel.ParallelCompiler.compile(files, return_diagnostics: true)
end

# Returns the traced function, and answers for blocks and marks as EXLA does.
defmodule TracedAsEXLA do
  @behaviour Nx.Defn.Compiler

  defdelegate __partitions_options__(opts), to: Nx.Defn.Debug
  defdelegate __to_backend__(opts), to: Nx.Defn.Debug
  defdelegate __compile__(key, vars, fun, opts), to: Nx.Defn.Debug
  defdelegate __jit__(key, vars, fun, args, opts), to: Nx.Defn.Debug
  defdelegate __early__(opts), to: EXLA
  defdelegate __runs_block__(struct), to: EXLA
end

[batch] = System.argv()
batch = String.to_integer(batch)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))

# The arguments live on the host: only their shapes are read.
Nx.default_backend({EXLA.Backend, client: :host})
x = Nx.broadcast(0.5, {batch, 1024})
y = Nx.broadcast(0.5, {batch, 10})

layer = fn model, bias, activation ->
  case activation do
    :block -> Axon.dense(model, 1024, activation: :gelu, use_bias: bias)
    :written -> model |> Axon.dense(1024, use_bias: bias) |> Axon.nx(&Models.gelu/1)
    :relu -> Axon.dense(model, 1024, activation: :relu, use_bias: bias)
    :written_relu -> model |> Axon.dense(1024, use_bias: bias) |> Axon.nx(&Nx.max(&1, 0))
  end
end

mb = &Float.round(&1 / 1.0e6, 1)
loss = &Axon.Losses.mean_squared_error(&1, &2, reduction: :mean)
optimizer = Polaris.Optimizers.sgd(learning_rate: 1.0e-3)

count = fn nodes ->
  nodes
  |> Enum.group_by(& &1.data.op)
  |> Enum.map(fn {op, nodes} -> "#{op} x#{length(nodes)} #{mb.(nodes |> Enum.map(&Nx.byte_size/1) |> Enum.sum())}" end)
  |> Enum.sort()
  |> Enum.join(", ")
end

for activation <- [:block, :written, :relu, :written_relu], bias <- [true, false] do
  model =
    Enum.reduce(1..8, Axon.input("x", shape: {nil, 1024}), fn _, model -> layer.(model, bias, activation) end)
    |> Axon.dense(10, use_bias: bias)

  {init, step} = Axon.Loop.train_step(model, loss, optimizer)
  data = {%{"x" => x}, y}
  state = Nx.Defn.jit(init, compiler: EXLA, client: :host).(data, Axon.ModelState.empty())

  bytes = fn options ->
    EXLA.Executable.memory_stats(EXLA.to_executable(step, [data, state], [client: client] ++ options)).temp_size_in_bytes
  end

  IO.puts("== activation #{activation}, bias #{bias}, batch #{batch}, #{client}")
  IO.puts("plain #{mb.(bytes.([]))} MB, default plan #{mb.(bytes.(recompute: []))} MB")
  found = EXLA.Defn.Recompute.search(step, [data, state], client: client)
  IO.puts("search #{mb.(found.memory)} MB with #{inspect(found.options)}")

  # Traced for a compiler that says which blocks it runs itself as EXLA does.
  traced = Nx.Defn.jit(step, compiler: TracedAsEXLA, recompute: true).(data, state)

  for {value, gradients} <- Nx.Defn.Recompute.gradients(traced) do
    plan = Nx.Defn.Recompute.plan(value, gradients)
    IO.puts("  the gradient reads #{mb.(plan.read_bytes)} MB: #{count.(plan.read)}")
    IO.puts("  kept #{mb.(plan.keep_bytes)} MB: #{count.(plan.keep)}")
    IO.puts("  computed again: #{count.(plan.again)}")
    IO.puts("  estimated peak #{mb.(plan.estimated_peak)} MB")
  end
end
