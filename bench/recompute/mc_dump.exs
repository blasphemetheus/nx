# Compiles one gradient and nothing else, so that a run under
# `XLA_FLAGS=--xla_dump_to=DIR` leaves the dumps of one program.
# Usage: mix run mc_dump.exs MODEL LAYERS WIDTH BATCH MODE [OPTIONS_FILE]
#
# MODE is one of:
#   search   - runs the search and writes the options it finds to OPTIONS_FILE
#   plain    - the plain gradient
#   marks    - the plan of OPTIONS_FILE, with EXLA acting on the marks
#   nomarks  - the plan of OPTIONS_FILE, with nothing marked
#   ignored  - the plan of OPTIONS_FILE with its marks, which EXLA leaves alone:
#              the program of `marks` without the barriers that fix its order
#   default  - the default plan, with EXLA acting on the marks
#
# Prints the memory XLA reports for the program. Env: BENCH_CLIENT (host|cuda).
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch, mode | rest] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))

weights = fn a, b -> Nx.template({layers, a, b}, :f32) end

{layer, params, x} =
  case model do
    "relu" ->
      {&Models.dense_relu/3, %{w: weights.(width, width)}, Nx.template({batch, width}, :f32)}

    "gelu" ->
      {&Models.dense_gelu/3, %{w: weights.(width, width)}, Nx.template({batch, width}, :f32)}

    "encoder" ->
      p = %{
        q: weights.(width, width),
        k: weights.(width, width),
        v: weights.(width, width),
        o: weights.(width, width),
        up: weights.(width, 4 * width),
        down: weights.(4 * width, width)
      }

      {&Models.encoder/3, p, Nx.template({batch, 128, width}, :f32)}
  end

loss = fn p, x -> Models.loss(x, p, layers, layer) end
plain = fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end

planned = fn options ->
  fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), options) end
end

memory = fn gradient, compiler ->
  executable = EXLA.to_executable(gradient, [params, x], [client: client] ++ compiler)
  EXLA.Executable.memory_stats(executable).temp_size_in_bytes
end

report = fn bytes -> IO.puts("#{model} #{mode}: #{Float.round(bytes / 1.0e6, 1)} MB") end

case {mode, rest} do
  {"search", [file]} ->
    {value, gradients} =
      Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)

    found = Nx.Defn.Recompute.search(value, gradients, measure: &memory.(planned.(&1), []))
    File.write!(file, inspect(found.options, limit: :infinity))
    report.(found.memory)

  {"plain", []} ->
    report.(memory.(plain, []))

  {"default", []} ->
    report.(memory.(planned.([]), []))

  {"marks", [file]} ->
    {options, _} = file |> File.read!() |> Code.eval_string()
    report.(memory.(planned.(options), []))

  {"nomarks", [file]} ->
    {options, _} = file |> File.read!() |> Code.eval_string()
    options = Keyword.merge(options, mark_value: false, mark_gradients: false)
    report.(memory.(planned.(options), release_early: false))

  {"ignored", [file]} ->
    {options, _} = file |> File.read!() |> Code.eval_string()
    options = Keyword.merge(options, mark_value: true, mark_gradients: true)
    report.(memory.(planned.(options), release_early: false))
end
