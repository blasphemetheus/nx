# Usage: elixir gen_graphs.exs OUT_DIR [PER_FAMILY]
#
# Writes synthetic HLO modules for sched_probe, PER_FAMILY (default 60) from
# each of six families, plus a few large ones (scale_*) for timing. Every
# graph is built from a fixed seed, so a run always writes the same files.
#
# A node is {id, kib, operands}. A node without operands becomes a parameter,
# one operand of the same size becomes tanh, two of the same size become add
# (both may reuse an operand's buffer, as in real programs), and anything else
# becomes a custom call, which may have any operands and any result size.

defmodule Gen do
  @sizes [1, 1, 4, 16, 64, 256, 1024]

  def size, do: Enum.random(@sizes)

  # Random graph. Each node reads one to three of the previous `window` nodes.
  def random(count, window) do
    nodes =
      Enum.reduce(1..count, [{0, size(), []}], fn id, nodes ->
        reach = Enum.take(nodes, window)
        picked = reach |> Enum.take_random(Enum.random(1..3)) |> Enum.map(&elem(&1, 0))
        [{id, size(), picked} | nodes]
      end)

    Enum.reverse(nodes)
  end

  # Forward chain and its backward pass. Backward step i reads activation i-1.
  def grad(layers, recompute_every) do
    widths = for _ <- 0..layers, do: Enum.random([64, 256, 1024])
    input = {0, Enum.at(widths, 0), []}
    weight = fn i -> 1000_000 + i end
    weights = for i <- 1..layers, do: {weight.(i), 16, []}

    forward =
      for i <- 1..layers, do: {i, Enum.at(widths, i), [i - 1, weight.(i)]}

    kept = fn i -> recompute_every == 0 or rem(i, recompute_every) == 0 end
    next = 2000_000

    {backward, _, _} =
      Enum.reduce(layers..1//-1, {[], layers, next}, fn i, {acc, above, next} ->
        # The activation that step i reads, recomputed from the nearest kept
        # one below it when it was not kept.
        {source, copies, next} =
          if kept.(i - 1) do
            {i - 1, [], next}
          else
            base = div(i - 1, recompute_every) * recompute_every

            {last, copies, next} =
              Enum.reduce((base + 1)..(i - 1), {base, [], next}, fn j, {from, copies, next} ->
                {next, [{next, Enum.at(widths, j), [from, weight.(j)]} | copies], next + 1}
              end)

            {last, copies, next}
          end

        gradient = {next, Enum.at(widths, i - 1), [above, source, weight.(i)]}
        weight_gradient = {next + 1, 16, [above, source]}
        {[weight_gradient, gradient | copies] ++ acc, next, next + 2}
      end)

    [input | weights] ++ forward ++ Enum.reverse(backward)
  end

  # Expression tree. Leaves are parameters.
  def tree(depth), do: tree(depth, 0) |> elem(0) |> Enum.reverse()

  defp tree(depth, next) do
    if depth == 0 or (depth < 4 and :rand.uniform() < 0.25) do
      leaf = {next, size(), []}
      first = {next + 1, size(), [next]}
      {[first, leaf], next + 2}
    else
      {nodes, tops, next} =
        Enum.reduce(1..Enum.random(1..3), {[], [], next}, fn _, {nodes, tops, next} ->
          {sub, after_sub} = tree(depth - 1, next)
          {sub ++ nodes, [elem(hd(sub), 0) | tops], after_sub}
        end)

      {[{next, size(), tops} | nodes], next + 1}
    end
  end

  # A root reading pairs of operands: one with a short history and a large
  # result, one with a long history, a high peak inside and a small result.
  def trap(pairs) do
    {nodes, tops, next} =
      Enum.reduce(1..pairs, {[], [], 0}, fn _, {nodes, tops, next} ->
        short = [{next + 1, Enum.random([256, 1024]), [next]}, {next, 1, []}]
        length = Enum.random(3..8)
        start = next + 2

        long =
          Enum.reduce(1..length, [{start, 1, []}], fn k, [{previous, _, _} | _] = chain ->
            kib = if k == length, do: 1, else: Enum.random([256, 1024, 1024])
            [{start + k, kib, [previous]} | chain]
          end)

        {long ++ short ++ nodes, [start + length, next + 1 | tops], start + length + 1}
      end)

    Enum.reverse([{next, 1, tops} | nodes])
  end

  # One source feeding several chains that are joined at the end.
  def fan(branches) do
    {nodes, tops, next} =
      Enum.reduce(1..branches, {[{0, size(), []}], [], 1}, fn _, {nodes, tops, next} ->
        length = Enum.random(1..6)

        chain =
          Enum.reduce(1..length, {[], 0, next}, fn _, {chain, previous, next} ->
            {[{next, size(), [previous]} | chain], next, next + 1}
          end)

        {links, top, next} = chain
        {links ++ nodes, [top | tops], next}
      end)

    Enum.reverse([{next, size(), tops} | nodes])
  end

  def write(path, nodes) do
    kib = Map.new(nodes, fn {id, kib, _} -> {id, kib} end)
    read = for {_, _, operands} <- nodes, operand <- operands, into: MapSet.new(), do: operand
    sinks = for {id, _, operands} <- nodes, operands != [], id not in read, do: id

    {lines, _} =
      Enum.map_reduce(nodes, 0, fn {id, size, operands}, parameter ->
        shape = "f32[#{size * 256}]"
        names = Enum.map_join(operands, ", ", &"%n#{&1}")

        case {operands, Enum.uniq(Enum.map(operands, &kib[&1]))} do
          {[], _} ->
            {"  %n#{id} = #{shape} parameter(#{parameter})", parameter + 1}

          {[_], [^size]} ->
            {"  %n#{id} = #{shape} tanh(#{names})", parameter}

          {[a, b], [^size]} when a != b ->
            {"  %n#{id} = #{shape} add(#{names})", parameter}

          _ ->
            {"  %n#{id} = #{shape} custom-call(#{names}), custom_call_target=\"f\"", parameter}
        end
      end)

    # Each result is reduced to 1 KiB so that the outputs do not set the peak.
    outputs = Enum.map(sinks, &"  %o#{&1} = f32[256] custom-call(%n#{&1}), custom_call_target=\"f\"")
    shapes = Enum.map_join(sinks, ", ", fn _ -> "f32[256]" end)
    root = "  ROOT %root = (#{shapes}) tuple(#{Enum.map_join(sinks, ", ", &"%o#{&1}")})"

    File.write!(path, Enum.join(["HloModule g\n", "ENTRY %main {"] ++ lines ++ outputs ++ [root, "}\n"], "\n"))
  end
end

[out | rest] = System.argv()
per_family = rest |> List.first("60") |> String.to_integer()
File.mkdir_p!(out)

families = [
  {"random", fn -> Gen.random(Enum.random(30..600), Enum.random([3, 8, 30, 200])) end},
  {"grad", fn -> Gen.grad(Enum.random(4..40), 0) end},
  {"ckpt", fn -> Gen.grad(Enum.random(6..40), Enum.random(2..6)) end},
  {"tree", fn -> Gen.tree(Enum.random(3..7)) end},
  {"trap", fn -> Gen.trap(Enum.random(1..6)) end},
  {"fan", fn -> Gen.fan(Enum.random(2..12)) end}
]

for {name, build} <- families, seed <- 1..per_family do
  :rand.seed(:exsss, {seed, :erlang.phash2(name), 7})
  number = String.pad_leading(Integer.to_string(seed), 3, "0")
  Gen.write(Path.join(out, "#{name}_#{number}.txt"), build.())
end

for count <- [1_000, 4_000, 16_000, 64_000] do
  :rand.seed(:exsss, {count, 1, 7})
  Gen.write(Path.join(out, "scale_random_#{count}.txt"), Gen.random(count, 30))
  :rand.seed(:exsss, {count, 2, 7})
  Gen.write(Path.join(out, "scale_ckpt_#{count}.txt"), Gen.grad(div(count, 8), 4))
end
