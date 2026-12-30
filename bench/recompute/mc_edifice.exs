# Models built with Edifice, trained with Axon's training step, plain and
# with the `:recompute` compiler option.
# Usage: mix run mc_edifice.exs mamba|mamba2|gated_ssm|lstm|gru BATCH LENGTH HIDDEN LAYERS
# Env: BENCH_CLIENT (host|cuda); POLARIS_SOURCE, AXON_SOURCE and EDIFICE_SOURCE,
# the source trees, which are compiled in memory; EDIFICE_BUILD, a `_build/dev/lib`
# whose other dependencies (Jason and the like) are put on the code path as built.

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

  case Kernel.ParallelCompiler.compile(files, return_diagnostics: true) do
    {:ok, _modules, _warnings} ->
      :ok

    {:error, errors, _warnings} ->
      for error <- Enum.take(errors, 5), do: IO.puts("#{source}: #{inspect(error, limit: 20)}")
      System.halt(1)
  end
end

[name, batch, length, hidden, layers] = System.argv()
[batch, length, hidden, layers] = Enum.map([batch, length, hidden, layers], &String.to_integer/1)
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
{_init, predict} = Axon.build(model, compiler: EXLA, client: client)
state0 = Axon.build(model, compiler: EXLA, client: client) |> elem(0) |> then(& &1.(inputs, Axon.ModelState.empty()))
y = Nx.broadcast(Nx.tensor(0.0, type: :f32), Nx.shape(predict.(state0, inputs)))

loss = &Axon.Losses.mean_squared_error(&1, &2, reduction: :mean)
optimizer = Polaris.Optimizers.sgd(learning_rate: 1.0e-3)
{init, step} = Axon.Loop.train_step(model, loss, optimizer)
data = {inputs, y}
state = Nx.Defn.jit(init, compiler: EXLA, client: client).(data, Axon.ModelState.empty())

mb = &Float.round(&1 / 1.0e6, 1)

compiled = fn options ->
  {us, executable} = :timer.tc(fn -> EXLA.to_executable(step, [data, state], [client: client] ++ options) end)
  {EXLA.Executable.memory_stats(executable).temp_size_in_bytes, div(us, 1000)}
end

run = fn options ->
  jit = EXLA.jit(step, [client: client] ++ options)
  after_one = jit.(data, state)
  {losses, _state} = Enum.map_reduce(1..10, after_one, fn _, state -> new = jit.(data, state); {Nx.to_number(new.loss), new} end)
  times = for _ <- 1..9, do: elem(:timer.tc(fn -> jit.(data, after_one).loss |> Nx.to_number() end), 0)
  {losses, times |> Enum.sort() |> Enum.at(4) |> Kernel./(1000) |> Float.round(1)}
end

IO.puts("== edifice #{name} batch=#{batch} length=#{length} hidden=#{hidden} layers=#{layers} client=#{client}")
{plain_bytes, plain_compile} = compiled.([])
{plain_losses, plain_ms} = run.([])
IO.puts("plain: #{mb.(plain_bytes)} MB, #{plain_ms} ms a step, compiled in #{plain_compile} ms, loss #{hd(plain_losses)} -> #{List.last(plain_losses)}")

report = fn label, options ->
  {bytes, _} = compiled.(options)
  {losses, ms} = run.(options)
  diff = Enum.zip_with(plain_losses, losses, fn a, b -> abs(a - b) / abs(a) end) |> Enum.max()
  IO.puts("#{label}: #{mb.(bytes)} MB, #{ms} ms a step, loss #{hd(losses)} -> #{List.last(losses)}, differs from plain by at most #{diff}")
end

report.("default plan", recompute: [])
report.("price 0.003, not searched", recompute: [recompute_price: 0.003])

if System.get_env("NO_SEARCH"), do: System.halt(0)

{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [data, state], client: client) end)
candidates = found.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
IO.puts("search took #{div(us, 1000)} ms for #{candidates} candidates over #{length(found.searches)} gradients")
report.("search", recompute: found.options)

# With MORE set: the search with the other rule for what a budget drops.
if System.get_env("MORE") do
  starts = for start <- [[], [recompute_price: 0.003], [recompute_price: 0.003, whole_recomputations: true]], do: start ++ [drops: :at_peak]
  {us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [data, state], client: client, starts: starts) end)
  candidates = found.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
  IO.puts("search, drops at the peak, took #{div(us, 1000)} ms for #{candidates} candidates")
  report.("search, drops at the peak", recompute: found.options)
end
