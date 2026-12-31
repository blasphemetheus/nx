# What the plan of a model built with Edifice keeps and computes again, what
# each option of the plan takes when compiled, and where the planner spends
# its time. Compiles and does not run.
# Usage: mix run mc_edifice_why.exs MODEL BATCH LENGTH HIDDEN LAYERS [plans] [planner]
# Env: as mc_edifice.exs.

for path <- :code.get_path(), String.ends_with?(List.to_string(path), "consolidated") do
  :code.del_path(path)
end

for protocol <- [Nx.Container, Nx.LazyContainer, Inspect, Enumerable, Collectable, String.Chars] do
  :code.purge(protocol)
  :code.delete(protocol)
end

ours = ~w(nx exla xla axon polaris edifice complex telemetry elixir_make fine)

for path <- Path.wildcard(Path.join(System.fetch_env!("EDIFICE_BUILD"), "*/ebin")),
    Path.basename(Path.dirname(path)) not in ours do
  Code.append_path(path)
end

for source <- ["POLARIS_SOURCE", "AXON_SOURCE", "EDIFICE_SOURCE"] do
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

[name, batch, length, hidden, layers | modes] = System.argv()
[batch, length, hidden, layers] = Enum.map([batch, length, hidden, layers], &String.to_integer/1)
modes = if modes == [], do: ["plans", "planner"], else: modes
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, 1.0, shape: shape, type: :f32) |> elem(0) end

common = [embed_dim: hidden, hidden_size: hidden, num_layers: layers, window_size: length]

model =
  case name do
    "mamba" -> Edifice.SSM.Mamba.build(common)
    "mamba2" -> Edifice.SSM.Mamba2.build(common)
    "gated_ssm" -> Edifice.SSM.GatedSSM.build(common)
    "lstm" -> Edifice.Recurrent.build(common ++ [cell_type: :lstm])
    "gru" -> Edifice.Recurrent.build(common ++ [cell_type: :gru])
  end

x = rand.({batch, length, hidden}, 1)
inputs = %{"state_sequence" => x}
{init_model, predict} = Axon.build(model, compiler: EXLA, client: client)
state0 = init_model.(inputs, Axon.ModelState.empty())
y = Nx.broadcast(Nx.tensor(0.0, type: :f32), Nx.shape(predict.(state0, inputs)))

loss = &Axon.Losses.mean_squared_error(&1, &2, reduction: :mean)
optimizer = Polaris.Optimizers.sgd(learning_rate: 1.0e-3)
{init, step} = Axon.Loop.train_step(model, loss, optimizer)
data = {inputs, y}
state = Nx.Defn.jit(init, compiler: EXLA, client: client).(data, Axon.ModelState.empty())

mb = &Float.round(&1 / 1.0e6, 1)
ms = &Float.round(&1 / 1000, 1)

count = fn nodes ->
  nodes
  |> Enum.group_by(& &1.data.op)
  |> Enum.map(fn {op, nodes} -> {nodes |> Enum.map(&Nx.byte_size/1) |> Enum.sum(), op, length(nodes)} end)
  |> Enum.sort(:desc)
  |> Enum.map_join(", ", fn {bytes, op, count} -> "#{op} x#{count} #{mb.(bytes)}" end)
end

IO.puts("== edifice #{name} batch=#{batch} length=#{length} hidden=#{hidden} layers=#{layers} client=#{client}")

{us, traced} = :timer.tc(fn -> Nx.Defn.jit(step, compiler: TracedAsEXLA, recompute: true).(data, state) end)
gradients = Nx.Defn.Recompute.gradients(traced)
IO.puts("traced in #{ms.(us)} ms, #{length(gradients)} gradients")

if "plans" in modes do
  for {value, grads} <- gradients do
    for {label, options} <- [{"default", []}, {"price 0.003", [recompute_price: 0.003]}] do
      plan = Nx.Defn.Recompute.plan(value, grads, options ++ [compiler: EXLA])
      IO.puts("plan #{label}: estimated peak #{mb.(plan.estimated_peak)} MB")
      IO.puts("  reads #{mb.(plan.read_bytes)} MB: #{count.(plan.read)}")
      IO.puts("  keeps #{mb.(plan.keep_bytes)} MB: #{count.(plan.keep)}")
      IO.puts("  computes again, #{mb.(plan.again_work)} MB moved: #{count.(plan.again)}")
    end
  end

  bytes = fn options ->
    {us, executable} = :timer.tc(fn -> EXLA.to_executable(step, [data, state], [client: client] ++ options) end)
    {EXLA.Executable.memory_stats(executable).temp_size_in_bytes, us}
  end

  variants = [
    {"plain", []},
    {"marked gradient left as traced", [recompute: {:each, [false]}]},
    {"keeps all it reads (price 1000)", [recompute: [recompute_price: 1000]]},
    {"default plan", [recompute: []]},
    {"default, gradients not marked", [recompute: [mark_gradients: false]]},
    {"default, nothing marked", [recompute: [mark_value: false, mark_gradients: false]]},
    {"default, EXLA ignores marks", [recompute: [], release_early: []]},
    {"default, a copy per reader", [recompute: [copies: :per_reader]]},
    {"default, copies auto", [recompute: [copies: :auto]]},
    {"price 0.003", [recompute: [recompute_price: 0.003]]},
    {"price 0.003, whole recomputations", [recompute: [recompute_price: 0.003, whole_recomputations: true]]},
    {"price 0.003, a copy per reader", [recompute: [recompute_price: 0.003, copies: :per_reader]]}
  ]

  for {label, options} <- variants do
    {memory, us} = bytes.(options)
    IO.puts("#{String.pad_trailing(label, 36)} #{String.pad_leading("#{mb.(memory)}", 9)} MB  compiled in #{ms.(us)} ms")
  end
end

# What the estimate counts at its peak and by step for one plan, with the
# memory of that plan compiled and nothing else compiled after the model,
# so that a dump of the run holds its program as the largest. OPTIONS names
# a file with the options of the plan.
if "offset" in modes do
  options =
    case System.get_env("OPTIONS") do
      nil -> []
      file -> file |> File.read!() |> Code.eval_string() |> elem(0)
    end

  mib = &Float.round(&1 / 1_048_576, 1)

  for {value, grads} <- gradients do
    plan = Nx.Defn.Recompute.plan(value, grads, options ++ [compiler: EXLA])
    kept = MapSet.new(plan.keep, & &1.data.id)
    again = MapSet.new(plan.again, & &1.data.id)

    show = fn held ->
      held
      |> Enum.group_by(fn {node, low, _high, bytes} ->
        kind =
          cond do
            MapSet.member?(kept, node.data.id) or low == -1 -> "kept"
            MapSet.member?(again, node.data.id) -> "computed again"
            true -> "of the gradient"
          end

        {kind, node.data.op, node.shape, bytes}
      end)
      |> Enum.sort_by(fn {{kind, _op, _shape, bytes}, nodes} -> {kind, -bytes * length(nodes)} end)
      |> Enum.each(fn {{kind, op, shape, bytes}, nodes} ->
        IO.puts("  #{String.pad_leading("#{length(nodes)}", 4)} x #{String.pad_trailing(kind, 16)} #{String.pad_trailing(to_string(op), 12)} #{String.pad_trailing(inspect(shape), 22)} #{String.pad_leading("#{mib.(bytes)}", 8)} MiB each")
      end)
    end

    at = fn step -> Enum.filter(plan.held, fn {_node, low, high, _bytes} -> low <= step and step <= high end) end
    total = fn held -> held |> Enum.map(&elem(&1, 3)) |> Enum.sum() end

    IO.puts("plan #{inspect(options)}: estimate #{mib.(plan.estimated_peak)} MiB, #{length(plan.held_at_peak)} results at its peak:")
    show.(plan.held_at_peak)

    timeline =
      plan.held
      |> Enum.map(&elem(&1, 1))
      |> Enum.uniq()
      |> Enum.sort()
      |> Enum.map_join(" ", fn step -> "#{step}:#{round(total.(at.(step)) / 1_048_576)}" end)

    IO.puts("the estimate by step (step:MiB): #{timeline}")

    for step <- String.split(System.get_env("STEPS", ""), ",", trim: true) do
      held = at.(String.to_integer(step))
      IO.puts("at step #{step} the estimate counts #{length(held)} results, #{mib.(total.(held))} MiB:")
      show.(held)
    end
  end

  executable = EXLA.to_executable(step, [data, state], client: client, recompute: options)
  IO.puts("measured #{mib.(EXLA.Executable.memory_stats(executable).temp_size_in_bytes)} MiB")
end

if "planner" in modes do
  private = [
    {"cut", {Nx.Defn.Recompute, :cut, 3}},
    {"min_cut", {Nx.Defn.Recompute, :min_cut, 3}},
    {"within_budget", {Nx.Defn.Recompute, :within_budget, 7}},
    {"peak", {Nx.Defn.Recompute, :peak, 2}},
    {"most_at_once", {Nx.Defn.Recompute, :most_at_once, 1}},
    {"recompute (the rewrite)", {Nx.Defn.Recompute, :recompute, 3}}
  ]

  Code.ensure_loaded!(Nx.Defn.Recompute)
  for {_label, mfa} <- private, do: 1 = :erlang.trace_pattern(mfa, true, [:local, :call_time])
  :erlang.trace(self(), true, [:call])

  report = fn label, fun ->
    for {_label, mfa} <- private, do: :erlang.trace_pattern(mfa, :restart, [:local, :call_time])
    {us, result} = :timer.tc(fun)
    IO.puts("#{label}: #{ms.(us)} ms")

    for {inner, mfa} <- private do
      {:call_time, calls} = :erlang.trace_info(mfa, :call_time)
      {calls, micros} = Enum.reduce(calls, {0, 0}, fn {_pid, c, s, m}, {calls, micros} -> {calls + c, micros + s * 1_000_000 + m} end)
      if calls > 0, do: IO.puts("    #{String.pad_trailing(inner, 26)} #{String.pad_leading("#{ms.(micros)}", 10)} ms in #{calls} calls")
    end

    result
  end

  for {value, grads} <- gradients do
    plan = report.("plan without options", fn -> Nx.Defn.Recompute.plan(value, grads) end)
    IO.puts("    reads #{length(plan.read)} results, keeps #{length(plan.keep)}, computes #{length(plan.again)} again")

    for start <- [[], [recompute_price: 0.003], [recompute_price: 0.003, whole_recomputations: true]],
        drops <- "DROPS" |> System.get_env("best at_peak") |> String.split() |> Enum.map(&String.to_atom/1) do
      options = start ++ [drops: drops]
      candidates = report.("candidates of #{inspect(options)}", fn -> Nx.Defn.Recompute.candidates(value, grads, options) end)
      estimates = candidates |> Enum.map(&elem(&1, 1)) |> Enum.uniq()
      IO.puts("    #{length(candidates)} candidates, estimates in MB: #{Enum.map_join(estimates, " ", &mb.(&1))}")
    end
  end

  report.("apply the default plan", fn -> Nx.Defn.Recompute.apply(traced, [], early: true, again: false) end)
  :erlang.trace(self(), false, [:call])
end
