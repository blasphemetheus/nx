# Writes the program of the dense GELU gradient as text, plain and with the
# plan the search finds on CUDA with the value and the gradients of the
# weights marked as early, the value alone, and neither. EXLA ties what is
# marked. The programs behind the two reports to XLA were written when the
# planner made the ties itself, and are in `jax/`.
# Usage: mix run mc_export.exs OUTDIR
Code.require_file("mc_models.exs", __DIR__)

[out] = System.argv()
File.mkdir_p!(out)
layers = String.to_integer(System.get_env("LAYERS", "8"))
budget = String.to_integer(System.get_env("BUDGET", "570425344"))
{width, batch} = {1024, 32768}
Nx.default_backend({EXLA.Backend, client: :cuda})

rand = fn shape, seed, scale ->
  Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0)
end

params = %{w: rand.({layers, width, width}, 1, 0.03)}
x = rand.({batch, width}, 2, 1.0)
loss = fn p, x -> Models.loss(x, p, layers, &Models.dense_gelu/3) end
plan = [memory_budget: budget, copies: :auto]

programs = [
  plain: fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end,
  untied: fn p, x ->
    Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), plan ++ [mark_value: false, mark_gradients: false])
  end,
  value_tied: fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), plan ++ [mark_gradients: false]) end,
  both_tied: fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), plan) end
]

for {name, gradient} <- programs do
  memory = EXLA.Executable.memory_stats(EXLA.to_executable(gradient, [params, x], client: :cuda)).temp_size_in_bytes
  %{mlir_module: text} = EXLA.to_mlir_module(gradient, [params, x])
  File.write!(Path.join(out, "#{name}.mlir"), text)
  IO.puts("#{name}: #{Float.round(memory / 1.0e6, 1)} MB with EXLA, #{byte_size(text)} bytes of text")
end
