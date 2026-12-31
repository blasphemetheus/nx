# Whether the plan the search finds at one batch size is the plan to use at another.
# Usage: mix run mc_reuse.exs MODEL LAYERS WIDTH BATCH
# The search runs at BATCH. Its plan is then applied at half and at twice BATCH,
# by the position of its candidate in the list, and compared with a search there.
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})

layer =
  case model do
    "relu" -> &Models.dense_relu/3
    "gelu" -> &Models.dense_gelu/3
    "encoder" -> &Models.encoder/3
  end

params =
  if model == "encoder" do
    w = fn a, b -> Nx.template({layers, a, b}, :f32) end
    %{q: w.(width, width), k: w.(width, width), v: w.(width, width), o: w.(width, width),
      up: w.(width, 4 * width), down: w.(4 * width, width)}
  else
    %{w: Nx.template({layers, width, width}, :f32)}
  end

input = fn batch ->
  if model == "encoder", do: Nx.template({batch, 128, width}, :f32), else: Nx.template({batch, width}, :f32)
end

mb = &Float.round(&1 / 1.0e6, 1)
loss = fn p, x -> Models.loss(x, p, layers, layer) end
base = [recompute_price: 0.003]

at = fn batch ->
  x = input.(batch)
  memory = fn options ->
    gradient = fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), options) end
    EXLA.Executable.memory_stats(EXLA.to_executable(gradient, [params, x], client: client)).temp_size_in_bytes
  end

  plain = EXLA.Executable.memory_stats(EXLA.to_executable(fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end, [params, x], client: client)).temp_size_in_bytes
  {value, gradients} = Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)
  candidates = Nx.Defn.Recompute.candidates(value, gradients, base)
  %{memory: memory, plain: plain, value: value, gradients: gradients, candidates: candidates}
end

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client}")
home = at.(batch)

for fraction <- [nil, 0.6] do
  budget = fn here -> if fraction, do: [memory_budget: round(fraction * here.plain)], else: [] end
  found = Nx.Defn.Recompute.search(home.value, home.gradients, [measure: home.memory] ++ base ++ budget.(home))
  index = Enum.find_index(home.candidates, fn {options, _estimate} -> options == found.options end)
  label = if fraction, do: "budget #{fraction} of plain", else: "least"
  IO.puts("#{label} at #{batch}: #{mb.(found.memory)} MB of #{mb.(home.plain)} plain, candidate #{index} of #{length(home.candidates)}")

  for other <- [div(batch, 2), batch * 2, batch * 4] do
    there = at.(other)
    searched = Nx.Defn.Recompute.search(there.value, there.gradients, [measure: there.memory] ++ base ++ budget.(there))
    {options, _estimate} = Enum.at(there.candidates, index)
    reused = there.memory.(options)
    # The options as they are, with the budget in bytes found at the first batch size.
    as_is = there.memory.(found.options)
    fits = if fraction, do: " (budget #{mb.(fraction * there.plain)})", else: ""

    IO.puts(
      "  at #{other}: searched #{mb.(searched.memory)} MB, same candidate #{mb.(reused)} MB, same options #{mb.(as_is)} MB, " <>
        "plain #{mb.(there.plain)}#{fits}, #{length(there.candidates)} candidates"
    )
  end
end
