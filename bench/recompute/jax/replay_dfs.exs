# Usage: elixir replay.exs [--rule NAME] [--peak] FILE...
#
# Replays XLA's depth-first memory scheduler (DFSMemoryScheduler) on the entry
# computation of an HLO text dump, then walks the resulting order counting the
# bytes alive at each step.
#
# The dump should be the module as scheduled with barriers still present
# (the "scheduled-gpu-module" file from --xla_dump_hlo_pass_re=.*), so the
# order in the file is the order XLA chose and the replay can be checked
# against it.
#
# --rule picks how operands are ordered at each instruction:
#   xla      XLA's rule: more accumulated extra users first, then more bytes
#   users    extra users only
#   bytes    accumulated bytes only
#   reverse  the opposite of XLA's rule
#   file     keep the order XLA chose (no replay; measures the dump itself)
# --peak lists the large values alive at the peak and what pulled each in.
defmodule Replay do
  @pointer 8
  @forwarding ~w(opt-barrier bitcast add-dependency get-tuple-element)
  @ignored ~w(parameter constant)

  def main(argv) do
    {opts, files} = OptionParser.parse!(argv, strict: [rule: :string, peak: :boolean, root: :boolean, path: :boolean, fork: :boolean])
    rule = Keyword.get(opts, :rule, "xla")

    for file <- files do
      instructions = parse(file)
      by_name = Map.new(instructions, &{&1.name, &1})
      file_order = Enum.map(instructions, & &1.name)
      # XLA accumulates its counters over the order it lists the unscheduled
      # computation in, and the caps depend on that order. FILE.pre.txt, when
      # present, is that listing.
      pre = String.replace_suffix(file, ".txt", ".pre.txt")
      listing = if File.exists?(pre), do: parse(pre), else: instructions
      stats = stats(listing)

      {order, parents} =
        if rule == "file", do: {file_order, %{}}, else: dfs(instructions, by_name, stats, rule)

      {peak, peak_step, live} = simulate(order, by_name)
      same = if rule == "file", do: "-", else: agreement(order, file_order)

      IO.puts(
        "#{Path.basename(file)} rule=#{rule}: #{length(order)} instructions, " <>
          "peak #{mib(peak)} MiB at step #{peak_step}, order matches the dump: #{same}"
      )

      if opts[:peak], do: report_peak(live, order, by_name, parents)

      # Walks down from the result along the operand the replay visits first,
      # and stops where XLA's dump shows a different operand finishing first.
      if opts[:path] do
        scheduled = file_order |> Enum.with_index() |> Map.new()
        before? = comparison(rule, stats)
        root = Enum.find(instructions, & &1.root?)

        Enum.reduce_while(1..400, root.name, fn _, name ->
          children = by_name[name].operands |> Enum.uniq() |> Enum.sort(before?)

          case children do
            [] ->
              {:halt, nil}

            [first | _] ->
              xla_first = Enum.min_by(children, &scheduled[&1])

              if first == xla_first do
                {:cont, first}
              else
                IO.puts("  at #{name} [#{by_name[name].opcode}] the replay visits #{first} first, XLA finishes #{xla_first} first")

                for child <- children do
                  {extra, size} = stats[child]
                  i = by_name[child]
                  IO.puts("    #{child} [#{i.opcode}] extra users #{extra}, bytes #{size}, own bytes #{i.bytes}, scheduled at #{scheduled[child]}")
                end

                {:halt, nil}
              end
          end
        end)
      end

      # At the first step where the replay and the dump differ, finds the
      # instruction where the two walks took different operands.
      if opts[:fork] && rule != "file" && order != file_order do
        step = Enum.zip(order, file_order) |> Enum.find_index(fn {a, b} -> a != b end)
        ours = Enum.at(order, step)
        theirs = Enum.at(file_order, step)
        below = fn top -> reachable([top], by_name, MapSet.new()) end

        fork =
          Stream.iterate(ours, &parents[&1])
          |> Enum.take_while(& &1)
          |> Enum.find(&MapSet.member?(below.(&1), theirs))

        IO.puts("  step #{step}: replay runs #{ours}, XLA runs #{theirs}; the walks part at #{fork} [#{by_name[fork].opcode}]")

        for child <- Enum.uniq(by_name[fork].operands ++ by_name[fork].control) do
          {extra, size} = stats[child]
          reach = below.(child)
          leads = Enum.filter([{"replay", ours}, {"XLA", theirs}], fn {_, n} -> MapSet.member?(reach, n) end) |> Enum.map(&elem(&1, 0))
          IO.puts("    #{child} [#{by_name[child].opcode}] extra users #{extra}, bytes #{size}, leads to: #{Enum.join(leads, ", ")}")
        end
      end

      if opts[:root] do
        root = Enum.find(instructions, & &1.root?)
        position = listing |> Enum.with_index() |> Map.new(fn {i, index} -> {i.name, index} end)
        scheduled = file_order |> Enum.with_index() |> Map.new()

        root.operands
        |> Enum.uniq()
        |> Enum.sort_by(&scheduled[&1])
        |> Enum.each(fn name ->
          {extra, size} = stats[name]
          IO.puts("  #{name}: extra users #{extra}, bytes #{size}, listed at #{position[name]}, scheduled at #{scheduled[name]}")
        end)

        IO.puts("  listing has #{length(listing)} instructions, cap on extra users #{length(listing)}")
      end
    end
  end

  ## Parsing

  def parse(file) do
    file
    |> File.stream!()
    |> Stream.drop_while(&(not String.starts_with?(&1, "ENTRY")))
    |> Stream.drop(1)
    |> Stream.take_while(&(not String.starts_with?(&1, "}")))
    |> Enum.map(&parse_line/1)
    |> Enum.reject(&is_nil/1)
    |> with_tuple_elements()
  end

  # The text prints a read of member k of a tuple-valued instruction inline
  # as `name#k`, but XLA holds a get-tuple-element instruction for it, which
  # has its own users. One is added here per distinct `name#k`, just before
  # its first reader.
  defp with_tuple_elements(instructions) do
    {reversed, _seen} =
      Enum.reduce(instructions, {[], MapSet.new()}, fn i, {acc, seen} ->
        {refs, {acc, seen}} =
          Enum.map_reduce(i.refs, {acc, seen}, fn
            {_name, nil} = ref, state ->
              {ref, state}

            {name, member}, {acc, seen} ->
              element = "#{name}##{member}"

              if MapSet.member?(seen, element) do
                {{element, nil}, {acc, seen}}
              else
                gte = %{name: element, type: "", opcode: "get-tuple-element", operands: [name], refs: [{name, member}], control: [], root?: false, bytes: 0}
                {{element, nil}, {[gte | acc], MapSet.put(seen, element)}}
              end
          end)

        {[%{i | refs: refs, operands: Enum.map(refs, &elem(&1, 0))} | acc], seen}
      end)

    Enum.reverse(reversed)
  end

  defp parse_line(line) do
    line = line |> String.trim() |> String.replace(~r{/\*.*?\*/}, "")
    {root?, line} = if String.starts_with?(line, "ROOT "), do: {true, String.trim_leading(line, "ROOT ")}, else: {false, line}

    case String.split(line, " = ", parts: 2) do
      [name, rest] ->
        {type, rest} = take_type(rest)
        [opcode, rest] = String.split(String.trim_leading(rest), "(", parts: 2)
        {args, attrs} = take_balanced(rest, 1, "")
        refs =
          Regex.scan(~r/%([\w.\-]+)(?:#(\d+))?/, args)
          |> Enum.map(fn
            [_, n] -> {"%" <> n, nil}
            [_, n, index] -> {"%" <> n, String.to_integer(index)}
          end)

        operands = Enum.map(refs, &elem(&1, 0))

        control =
          case Regex.run(~r/control-predecessors=\{([^}]*)\}/, attrs) do
            [_, list] -> Regex.scan(~r/%[\w.\-]+/, list) |> List.flatten()
            nil -> []
          end

        %{name: name, type: type, opcode: opcode, operands: operands, refs: refs, control: control, root?: root?, bytes: bytes(opcode, type)}

      _ ->
        nil
    end
  end

  defp take_type("(" <> rest) do
    {inside, rest} = take_balanced(rest, 1, "")
    {"(" <> inside <> ")", rest}
  end

  defp take_type(rest) do
    [type, rest] = String.split(rest, " ", parts: 2)
    {type, rest}
  end

  defp take_balanced(<<")", rest::binary>>, 1, acc), do: {acc, rest}
  defp take_balanced(<<")", rest::binary>>, depth, acc), do: take_balanced(rest, depth - 1, acc <> ")")
  defp take_balanced(<<"(", rest::binary>>, depth, acc), do: take_balanced(rest, depth + 1, acc <> "(")
  defp take_balanced(<<char::utf8, rest::binary>>, depth, acc), do: take_balanced(rest, depth, acc <> <<char::utf8>>)

  # Bytes of the values an instruction defines itself. Forwarding
  # instructions define none; a tuple defines its table of pointers.
  defp bytes(opcode, _type) when opcode in @forwarding, do: 0
  defp bytes("tuple", type), do: @pointer * length(leaf_types(type))
  defp bytes(_opcode, type), do: type |> leaf_types() |> Enum.map(&leaf_bytes/1) |> Enum.sum()

  defp leaf_types(type), do: Regex.scan(~r/(\w+)\[([\d,]*)\]/, type)

  defp leaf_bytes([_, element, dims]) do
    width =
      case element do
        "token" -> 0
        "pred" -> 1
        <<_::utf8, bits::binary>> -> div(String.to_integer(bits), 8)
      end

    dims |> String.split(",", trim: true) |> Enum.map(&String.to_integer/1) |> Enum.product() |> Kernel.*(width)
  end

  ## XLA's accumulated counters

  def stats(instructions) do
    users =
      Enum.reduce(instructions, %{}, fn i, acc ->
        Enum.reduce(Enum.uniq(i.operands), acc, fn operand, acc -> Map.update(acc, operand, 1, &(&1 + 1)) end)
      end)

    total = length(instructions)

    {stats, _} =
      Enum.reduce(instructions, {%{}, 0}, fn i, {stats, cumulative} ->
        if i.opcode in @ignored do
          {Map.put(stats, i.name, {0, 0}), cumulative}
        else
          count = Map.get(users, i.name, 0)
          cumulative = cumulative + i.bytes

          {extra, size} =
            Enum.reduce(Enum.uniq(i.operands), {max(count - 1, 0), i.bytes}, fn operand, {extra, size} ->
              {operand_extra, operand_size} = Map.fetch!(stats, operand)
              {extra + operand_extra, size + operand_size}
            end)

          {Map.put(stats, i.name, {min(extra, total), min(size, cumulative)}), cumulative}
        end
      end)

    stats
  end

  ## The depth-first walk

  def dfs(instructions, by_name, stats, rule) do
    before? = comparison(rule, stats)
    used = instructions |> Enum.flat_map(&(&1.operands ++ &1.control)) |> MapSet.new()
    root = Enum.find(instructions, & &1.root?)
    unreachable = for i <- instructions, not i.root?, not MapSet.member?(used, i.name), do: i.name

    {order, _state, parents} =
      Enum.reduce(unreachable ++ [root.name], {[], %{}, %{}}, fn start, acc -> walk([start], by_name, before?, acc) end)

    {Enum.reverse(order), parents}
  end

  defp walk([], _by_name, _before?, acc), do: acc

  defp walk([name | stack], by_name, before?, {order, state, parents}) do
    case Map.get(state, name) do
      :visited ->
        walk(stack, by_name, before?, {order, state, parents})

      :visiting ->
        walk(stack, by_name, before?, {[name | order], Map.put(state, name, :visited), parents})

      nil ->
        i = Map.fetch!(by_name, name)
        children = Enum.reject(i.operands ++ i.control, &(Map.get(state, &1) == :visited))
        children = Enum.sort(children, before?)
        parents = Enum.reduce(children, parents, &Map.put(&2, &1, name))
        walk(children ++ [name | stack], by_name, before?, {order, Map.put(state, name, :visiting), parents})
    end
  end

  defp comparison(rule, stats) do
    key =
      case rule do
        "xla" -> fn name -> {extra, size} = stats[name]; {-extra, -size, name} end
        "users" -> fn name -> {extra, _} = stats[name]; {-extra, name} end
        "bytes" -> fn name -> {_, size} = stats[name]; {-size, name} end
        "reverse" -> fn name -> {extra, size} = stats[name]; {extra, size, name} end
      end

    fn a, b -> key.(a) <= key.(b) end
  end

  ## Bytes alive along an order

  def simulate(order, by_name) do
    index = order |> Enum.with_index() |> Map.new()

    last_use =
      Enum.reduce(order, %{}, fn name, acc ->
        i = by_name[name]
        step = index[name]
        Enum.reduce(i.refs, acc, fn ref, acc ->
          Enum.reduce(sources(ref, by_name), acc, &Map.update(&2, &1, step, fn old -> max(old, step) end))
        end)
      end)

    root = Enum.find(order, &by_name[&1].root?)
    final = length(order)
    last_use = Enum.reduce(sources({root, nil}, by_name), last_use, &Map.put(&2, &1, final))

    frees =
      Enum.reduce(last_use, %{}, fn {name, step}, acc -> Map.update(acc, step, [name], &[name | &1]) end)

    {_, peak, peak_step, peak_live, _} =
      Enum.reduce(order, {0, 0, 0, [], MapSet.new()}, fn name, {alive, peak, peak_step, peak_live, live} ->
        i = by_name[name]
        step = index[name]
        counted? = i.opcode not in @ignored and i.bytes > 0
        alive = if counted?, do: alive + i.bytes, else: alive
        live = if counted?, do: MapSet.put(live, name), else: live

        {peak, peak_step, peak_live} =
          if alive > peak, do: {alive, step, MapSet.to_list(live)}, else: {peak, peak_step, peak_live}

        dead = for dead <- Map.get(frees, step, []), MapSet.member?(live, dead), do: dead
        dead = if counted? and not Map.has_key?(last_use, name), do: [name | dead], else: dead
        freed = dead |> Enum.map(&by_name[&1].bytes) |> Enum.sum()
        {alive - freed, peak, peak_step, peak_live, Enum.reduce(dead, live, &MapSet.delete(&2, &1))}
      end)

    {peak, peak_step, Enum.map(peak_live, &{&1, index[&1], Map.get(last_use, &1)})}
  end

  # The instructions whose values a reference reads, through forwarding
  # instructions. `name#k` on a barrier or tuple reads only member k.
  defp sources({name, member}, by_name) do
    i = by_name[name]

    case {i.opcode, member} do
      {"tuple", nil} -> [name | Enum.flat_map(i.refs, &sources(&1, by_name))]
      {"tuple", member} -> sources(Enum.at(i.refs, member), by_name)
      {"opt-barrier", member} ->
        case hd(i.refs) do
          {operand, nil} -> sources({operand, member}, by_name)
          ref -> sources(ref, by_name)
        end

      {opcode, _} when opcode in @forwarding -> sources(hd(i.refs), by_name)
      _ -> [name]
    end
  end

  defp reachable([], _by_name, seen), do: seen

  defp reachable([name | rest], by_name, seen) do
    if MapSet.member?(seen, name) do
      reachable(rest, by_name, seen)
    else
      i = by_name[name]
      reachable(i.operands ++ i.control ++ rest, by_name, MapSet.put(seen, name))
    end
  end

  ## Reporting

  # The added get-tuple-element instructions have no position in the dump,
  # so they are left out of the comparison.
  defp agreement(order, file_order) do
    real = fn list -> Enum.reject(list, &String.contains?(&1, "#")) end
    {order, file_order} = {real.(order), real.(file_order)}

    if order == file_order do
      "yes"
    else
      first = Enum.zip(order, file_order) |> Enum.find_index(fn {a, b} -> a != b end)
      window = fn list -> list |> Enum.slice(max(first - 2, 0), 7) |> Enum.join(" ") end
      "no, first difference at step #{first} of #{length(file_order)}\n  replay: #{window.(order)}\n  dump:   #{window.(file_order)}"
    end
  end

  defp report_peak(live, order, by_name, parents) do
    at = order |> Enum.with_index() |> Map.new(fn {name, index} -> {index, name} end)

    live
    |> Enum.filter(fn {name, _, _} -> by_name[name].bytes >= 1_000_000 end)
    |> Enum.sort_by(fn {_, defined, _} -> defined end)
    |> Enum.each(fn {name, defined, last} ->
      i = by_name[name]
      user = if last && at[last], do: at[last], else: "result"
      pulled = chain(name, parents, by_name, 3)

      IO.puts(
        "  #{mib(i.bytes)} MiB #{name} defined at #{defined}, last used at #{inspect(last)} by #{user}; pulled in by #{pulled}"
      )
    end)
  end

  defp chain(_name, _parents, _by_name, 0), do: "..."

  defp chain(name, parents, by_name, depth) do
    case parents[name] do
      nil -> "(root)"
      parent -> "#{parent} [#{by_name[parent].opcode}] <- " <> chain(parent, parents, by_name, depth - 1)
    end
  end

  defp mib(bytes), do: Float.round(bytes / 1_048_576, 2)
end

Replay.main(System.argv())
