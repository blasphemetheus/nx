# Models built with Axon, trained with Axon's own training step, plain and
# with the `:recompute` compiler option.
# Usage: mix run mc_axon.exs mlp|conv BATCH
# Env: BENCH_CLIENT (host|cuda), AXON_SOURCE and POLARIS_SOURCE, the source
# trees of Axon and Polaris, which are compiled in memory.

# Axon derives protocols of Nx for its structs. A consolidated protocol
# does not see an implementation compiled after it, so the protocols are
# loaded again as Nx compiled them.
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

[model_name, batch] = System.argv()
batch = String.to_integer(batch)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, 1.0, shape: shape, type: :f32) |> elem(0) end

{model, x, y} =
  case model_name do
    "mlp" ->
      model =
        Enum.reduce(1..8, Axon.input("x", shape: {nil, 1024}), fn _, model ->
          Axon.dense(model, 1024, activation: :gelu)
        end)
        |> Axon.dense(10)

      {model, rand.({batch, 1024}, 1), rand.({batch, 10}, 2)}

    "conv" ->
      model =
        Enum.reduce(1..8, Axon.input("x", shape: {nil, 32, 32, 64}), fn _, model ->
          model |> Axon.conv(64, kernel_size: 3, padding: :same) |> Axon.batch_norm() |> Axon.relu()
        end)
        |> Axon.global_avg_pool()
        |> Axon.dense(10)

      {model, rand.({batch, 32, 32, 64}, 1), rand.({batch, 10}, 2)}
  end

loss = &Axon.Losses.mean_squared_error(&1, &2, reduction: :mean)
optimizer = Polaris.Optimizers.sgd(learning_rate: 1.0e-3)
{init, step} = Axon.Loop.train_step(model, loss, optimizer)
data = {%{"x" => x}, y}
state = Nx.Defn.jit(init, compiler: EXLA, client: client).(data, Axon.ModelState.empty())

mb = &Float.round(&1 / 1.0e6, 1)
bytes = &EXLA.Executable.memory_stats(EXLA.to_executable(step, [data, state], [client: client] ++ &1)).temp_size_in_bytes

run = fn options ->
  jit = EXLA.jit(step, [client: client] ++ options)
  after_one = jit.(data, state)
  {losses, _state} = Enum.map_reduce(1..20, after_one, fn _, state -> new = jit.(data, state); {Nx.to_number(new.loss), new} end)
  times = for _ <- 1..9, do: elem(:timer.tc(fn -> jit.(data, after_one).loss |> Nx.to_number() end), 0)
  {losses, times |> Enum.sort() |> Enum.at(4) |> Kernel./(1000) |> Float.round(1)}
end

IO.puts("== axon #{model_name} batch=#{batch} client=#{client}")
{plain_losses, plain_ms} = run.([])
IO.puts("plain: #{mb.(bytes.([]))} MB, #{plain_ms} ms, loss #{hd(plain_losses)} -> #{List.last(plain_losses)}")

report = fn name, options ->
  {losses, ms} = run.(options)
  diff = Enum.zip_with(plain_losses, losses, fn a, b -> abs(a - b) / abs(a) end) |> Enum.max()
  IO.puts("#{name}: #{mb.(bytes.(options))} MB, #{ms} ms, loss #{hd(losses)} -> #{List.last(losses)}, differs from plain by at most #{diff}")
end

report.("default plan", recompute: [])
{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [data, state], client: client) end)
candidates = found.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
IO.puts("search took #{div(us, 1000)} ms for #{candidates} candidates over #{length(found.searches)} gradients")
report.("search", recompute: found.options)
IO.puts("recompute: true compiles to #{mb.(bytes.(recompute: true))} MB")

# Through Axon's loop, which passes the option on to the compiler.
loop = Axon.Loop.trainer(model, loss, optimizer, log: 0)
batches = Stream.repeatedly(fn -> data end)
for options <- [[], [recompute: true]] do
  final = Axon.Loop.run(loop, batches, Axon.ModelState.empty(), [compiler: EXLA, client: client, iterations: 20, epochs: 1] ++ options)
  IO.puts("Axon.Loop.run #{inspect(Keyword.keys(options))}: loss after 20 iterations #{Nx.to_number(final.step_state.loss)}")
end
