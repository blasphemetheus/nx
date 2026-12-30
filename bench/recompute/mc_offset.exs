# What the estimate of a plan counts at its peak, next to the memory XLA
# reports for the plan, to set against the values the scheduler probe lists
# as alive at XLA's peak (PEAK_OF) for the dump of the same program.
# Usage: mix run mc_offset.exs MODEL LAYERS WIDTH BATCH [OPTIONS_FILE]
# Env: BENCH_CLIENT (host|cuda). Without a file, the plan without options.
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch | rest] = System.argv()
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

options =
  case rest do
    [] -> []
    [file] -> file |> File.read!() |> Code.eval_string() |> elem(0)
  end

loss = fn p, x -> Models.loss(x, p, layers, layer) end
mib = &Float.round(&1 / 1_048_576, 1)

{value, gradients} =
  Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)

plan = Nx.Defn.Recompute.plan(value, gradients, options ++ [compiler: EXLA])
kept = MapSet.new(plan.keep, & &1.data.id)

gradient = fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), options) end
measured = EXLA.Executable.memory_stats(EXLA.to_executable(gradient, [params, x], client: client)).temp_size_in_bytes

IO.puts("== #{model} #{layers} #{width} #{batch} #{client} #{inspect(options)}")
IO.puts("estimate #{mib.(plan.estimated_peak)} MiB, measured #{mib.(measured)} MiB, #{mib.(measured - plan.estimated_peak)} MiB apart")
counted = plan.held_at_peak |> Enum.map(&elem(&1, 3)) |> Enum.sum()
IO.puts("the estimate counts #{length(plan.held_at_peak)} results at its peak, #{mib.(counted)} MiB:")

show = fn held ->
held
|> Enum.map(fn {node, low, high, bytes} ->
  kind =
    cond do
      MapSet.member?(kept, node.data.id) -> "kept"
      low == -1 -> "kept"
      Enum.any?(plan.again, &(&1.data.id == node.data.id)) -> "computed again"
      true -> "of the gradient"
    end

  {kind, node.data.op, node.shape, bytes, low, high}
end)
|> Enum.sort_by(fn {kind, _op, _shape, bytes, low, _high} -> {kind, -bytes, low} end)
|> Enum.each(fn {kind, op, shape, bytes, low, high} ->
  IO.puts("  #{String.pad_trailing(kind, 16)} #{String.pad_trailing(to_string(op), 10)} #{String.pad_trailing(inspect(shape), 22)} #{String.pad_leading("#{mib.(bytes)}", 8)} MiB  steps #{low} to #{high}")
end)
end

show.(plan.held_at_peak)

# The estimate at every step something starts at, and with STEPS=a,b what it
# counts at those steps.
at = fn step -> Enum.filter(plan.held, fn {_node, low, high, _bytes} -> low <= step and step <= high end) end
total = fn held -> held |> Enum.map(&elem(&1, 3)) |> Enum.sum() end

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
