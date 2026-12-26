# Where the planner's time goes. Runs from the nx directory, no compiler.
# Usage: mix run mc_plan_time.exs MODEL LAYERS WIDTH BATCH [profile]
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch | rest] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
zeros = fn shape -> Nx.broadcast(Nx.tensor(0.5, type: :f32), shape) end

{layer, params, x} =
  case model do
    "relu" -> {&Models.dense_relu/3, %{w: zeros.({layers, width, width})}, zeros.({batch, width})}
    "gelu" -> {&Models.dense_gelu/3, %{w: zeros.({layers, width, width})}, zeros.({batch, width})}
    "encoder" ->
      w = fn a, b -> zeros.({layers, a, b}) end
      p = %{q: w.(width, width), k: w.(width, width), v: w.(width, width), o: w.(width, width),
            up: w.(width, 4 * width), down: w.(4 * width, width)}
      {&Models.encoder/3, p, zeros.({batch, 128, width})}
  end

loss = fn p, x -> Models.loss(x, p, layers, layer) end
ms = fn fun -> {us, result} = :timer.tc(fun); {Float.round(us / 1000, 1), result} end

{trace_ms, {value, gradients}} =
  ms.(fn -> Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x) end)

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch}")
IO.puts("trace: #{trace_ms} ms")

base = [mode: :conservative]
{plan_ms, plan} = ms.(fn -> Nx.Defn.Recompute.plan(value, gradients, base) end)
IO.puts("plan without a budget: #{plan_ms} ms, #{length(plan.read)} read, #{length(plan.keep)} kept")

for search <- [[budget_order: :estimate], [budget_order: :spread], [budget_order: :spread, budget_flat_drops: 2]] do
  {budget_ms, plan} = ms.(fn -> Nx.Defn.Recompute.plan(value, gradients, base ++ [memory_budget: 0] ++ search) end)
  IO.puts("plan with a budget of 0, #{inspect(search)}: #{budget_ms} ms, #{length(plan.keep)} kept")
end

{list_ms, candidates} = ms.(fn -> Nx.Defn.Recompute.candidates(value, gradients, base) end)
IO.puts("candidates: #{list_ms} ms, #{length(candidates)} listed")

{first_ms, _plan} = ms.(fn -> Nx.Defn.Recompute.plan(value, gradients, candidates |> hd() |> elem(0)) end)
IO.puts("plan of the first candidate: #{first_ms} ms")

if rest == ["profile"] do
  :eprof.start()
  :eprof.profile(fn -> Nx.Defn.Recompute.plan(value, gradients, base ++ [memory_budget: 0]) end)
  :eprof.analyze(:total, sort: :time, filter: [time: 20_000.0])
end
