# The eight dense + GELU layers by themselves, in each clause of a cond,
# and in the body of a while, plain and planned.
# Usage: mix run mc_scoped.exs
# Env: BENCH_CLIENT (host|cuda), BATCH (default 4096)
defmodule Scoped do
  import Nx.Defn

  defn gelu(h), do: h * (0.5 * (1.0 + Nx.erf(h / 1.4142135)))

  defn stack(x, w) do
    x = gelu(Nx.dot(x, w[0])); x = gelu(Nx.dot(x, w[1])); x = gelu(Nx.dot(x, w[2])); x = gelu(Nx.dot(x, w[3]))
    x = gelu(Nx.dot(x, w[4])); x = gelu(Nx.dot(x, w[5])); x = gelu(Nx.dot(x, w[6])); gelu(Nx.dot(x, w[7]))
  end

  defn flat(w, x, _flag), do: Nx.sum(stack(x, w))

  defn in_cond(w, x, flag) do
    out = if flag > 0, do: stack(x, w), else: stack(x * 2, w)
    Nx.sum(out)
  end

  defn in_while(w, x, _flag) do
    {x, _, _} =
      while {x, w, i = 0}, i < 8 do
        {gelu(Nx.dot(x, w[i])), w, i + 1}
      end

    Nx.sum(x)
  end

  defn step(w, x, flag, opts \\ []) do
    case opts[:model] do
      :flat -> value_and_grad(w, &flat(&1, x, flag))
      :cond -> value_and_grad(w, &in_cond(&1, x, flag))
      :while -> value_and_grad(w, &in_while(&1, x, flag))
    end
  end
end

client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
batch = String.to_integer(System.get_env("BATCH", "4096"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed, scale -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0) end
w = rand.({8, 1024, 1024}, 1, 0.03)
x = rand.({batch, 1024}, 2, 1.0)
flag = Nx.tensor(1)
mb = &Float.round(&1 / 1.0e6, 1)

for model <- [:flat, :cond, :while] do
  step = &Scoped.step(&1, &2, &3, model: model)
  bytes = &EXLA.Executable.memory_stats(EXLA.to_executable(step, [w, x, flag], [client: client] ++ &1)).temp_size_in_bytes
  ms = fn options ->
    jit = EXLA.jit(step, [client: client] ++ options)
    jit.(w, x, flag)
    times = for _ <- 1..5, do: elem(:timer.tc(fn -> jit.(w, x, flag) |> elem(0) |> Nx.to_number() end), 0)
    times |> Enum.sort() |> Enum.at(2) |> Kernel./(1000) |> Float.round(1)
  end
  {_, plain} = EXLA.jit(step, client: client).(w, x, flag)
  line = fn name, options ->
    {_, grad} = EXLA.jit(step, [client: client] ++ options).(w, x, flag)
    diff = Nx.subtract(grad, plain) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    IO.puts("#{model} #{name}: #{mb.(bytes.(options))} MB, #{ms.(options)} ms, grad diff #{diff}")
  end
  line.("plain", [])
  line.("default plan", recompute: [])
  line.("recompute: true", recompute: true)
  line.("recompute budget 0", recompute: [memory_budget: 0])
end
