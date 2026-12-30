# Where the time of `EXLA.Defn.Recompute.search/3` goes.
# Usage: mix run mc_search_profile.exs MODEL LAYERS WIDTH BATCH
# Env: BENCH_CLIENT (host|cuda)
#
# The functions below are traced with the call time of the runtime, which
# gives each the time spent in it and in what it calls that is not in the
# list. The time of the search that none of them accounts for is printed
# as well: it is the time in native code, which that trace does not see.
Code.require_file("mc_models.exs", __DIR__)
[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))

weights = fn shape -> Nx.template(shape, :f32) end

{layer, params, x} =
  case model do
    "gelu_split" ->
      {&Models.dense_gelu_split/3, Map.new(0..(layers - 1), &{&1, weights.({width, width})}),
       weights.({batch, width})}

    "relu_split" ->
      {&Models.dense_relu_split/3, Map.new(0..(layers - 1), &{&1, weights.({width, width})}),
       weights.({batch, width})}

    "encoder_split" ->
      shapes = [q: {width, width}, k: {width, width}, v: {width, width}, o: {width, width}] ++
                 [up: {width, 4 * width}, down: {4 * width, width}]

      p = for i <- 0..(layers - 1), {name, shape} <- shapes, into: %{}, do: {{name, i}, weights.(shape)}
      {&Models.encoder_split/3, p, weights.({batch, 128, width})}

    "conv" ->
      {&Models.conv_gelu/3, Map.new(0..(layers - 1), &{&1, weights.({width, width, 3, 3})}),
       weights.({batch, width, 32, 32})}
  end

step = fn params, x ->
  {loss, grads} = Nx.Defn.value_and_grad(params, &Models.loss(x, &1, layers, layer))
  {loss, Map.new(params, fn {k, v} -> {k, Nx.subtract(v, Nx.multiply(grads[k], 0.01))} end)}
end

traced = [
  {"tracing the function and its gradient", {EXLA.Defn.Recompute, :__search__, 6}},
  {"listing the candidates and their estimates", {Nx.Defn.Recompute, :search, 3}},
  {"planning a candidate", {Nx.Defn.Recompute, :apply, 3}},
  {"EXLA's pass for early results", {EXLA.Defn.ReleaseEarly, :apply, 2}},
  {"the rest of EXLA's compilation", {EXLA.Defn, :__compile__, 4}},
  {"building the MLIR module", {EXLA.MLIR.Module, :new, 3}},
  {"calling the XLA compiler", {EXLA.MLIR.Module, :compile, 5}},
  {"reading the memory of the program", {EXLA.Executable, :memory_stats, 1}}
]

# A plain compilation first, so that nothing below pays for loading code
# or starting the client.
EXLA.to_executable(step, [params, x], client: client)

for {_label, {module, _, _} = mfa} <- traced do
  # A pattern matches nothing in a module that is not loaded yet.
  Code.ensure_loaded!(module)
  1 = :erlang.trace_pattern(mfa, true, [:local, :call_time])
end

:erlang.trace(self(), true, [:call])
{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
:erlang.trace(self(), false, [:call])

candidates = found.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
ms = &Float.round(&1 / 1000, 1)

IO.puts("== #{model} #{layers} #{width} #{batch} #{client}")
IO.puts("search: #{ms.(us)} ms, #{candidates} candidates and the plain gradient compiled")

seen =
  for {label, mfa} <- traced do
    {:call_time, calls} = :erlang.trace_info(mfa, :call_time)
    {count, micros} = Enum.reduce(calls, {0, 0}, fn {_pid, c, s, m}, {count, micros} -> {count + c, micros + s * 1_000_000 + m} end)
    share = Float.round(100 * micros / us, 1)
    IO.puts("  #{String.pad_trailing(label, 44)} #{String.pad_leading("#{ms.(micros)}", 9)} ms  #{share}%  #{count} calls")
    micros
  end

rest = us - Enum.sum(seen)
IO.puts("  #{String.pad_trailing("native code (the XLA compiler)", 44)} #{String.pad_leading("#{ms.(rest)}", 9)} ms  #{Float.round(100 * rest / us, 1)}%")
