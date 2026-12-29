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
  import Bitwise

  @xla_rules ~w(post list xla)
  @candidate_rules ~w(honest small sethi given_rev frontend bfs ahead eager lazy slack outputs random local repair anneal genetic segments)
  # Candidates that cost about as much as one of XLA's own schedulers.
  @cheap_rules ~w(honest small sethi given_rev frontend bfs ahead eager lazy slack outputs)

  def main(argv) do
    {opts, files} =
      OptionParser.parse!(argv, strict: [rule: :string, peak: :boolean, root: :boolean, path: :boolean, fork: :boolean, table: :boolean, learn: :boolean])

    cond do
      opts[:table] -> table(files)
      opts[:learn] -> learn(files)
      true -> detail(opts, files)
    end
  end

  ## A learned priority for operands

  # Each operand gets a score that is a weighted sum of six numbers known
  # before scheduling, and the depth-first walk visits the highest score
  # first. The weights are searched on every other file and then tried on
  # the files in between, which the search never saw.
  @features 6

  defp learn(files) do
    :rand.seed(:exsss, {401, 402, 403})

    programs =
      Enum.map(files, fn file ->
        instructions = parse(file)
        by_name = Map.new(instructions, &{&1.name, &1})
        pre = String.replace_suffix(file, ".txt", ".pre.txt")
        listing = if File.exists?(pre), do: parse(pre), else: instructions
        prep = prepare(listing, by_name)
        pick = ~w(post list xla) |> Enum.map(&elem(order_for(&1, instructions, by_name, stats(listing), listing, [], prep), 0)) |> Enum.map(&elem(score(&1, prep), 0)) |> Enum.min()
        %{name: Path.basename(file, ".txt"), instructions: instructions, by_name: by_name, prep: prep, pick: pick, features: features(listing, prep)}
      end)

    peak = fn weights, program ->
      keys = Map.new(program.features, fn {name, values} -> {name, -(Enum.zip(weights, values) |> Enum.map(fn {w, v} -> w * v end) |> Enum.sum())} end)
      decode(keys, program.instructions, program.by_name) |> score(program.prep) |> elem(0)
    end

    {train, test} = programs |> Enum.with_index() |> Enum.split_with(fn {_, k} -> rem(k, 2) == 0 end)
    {train, test} = {Enum.map(train, &elem(&1, 0)), Enum.map(test, &elem(&1, 0))}
    loss = fn weights -> train |> Enum.map(&(peak.(weights, &1) / &1.pick)) |> Enum.sum() end
    draw = fn -> Enum.map(1..@features, fn _ -> :rand.uniform() * 2 - 1 end) end

    start = 1..150 |> Enum.map(fn _ -> draw.() end) |> Enum.map(&{loss.(&1), &1}) |> Enum.min_by(&elem(&1, 0))

    {_, weights} =
      Enum.reduce(1..100, start, fn _, {best, weights} ->
        nudged = Enum.map(weights, &(&1 + :rand.normal() * 0.2))
        new = loss.(nudged)
        if new < best, do: {new, nudged}, else: {best, weights}
      end)

    IO.puts("weights (history readers, history bytes, own bytes, readers, XLA count, XLA bytes): " <> Enum.map_join(weights, " ", &Float.round(&1, 2)))
    IO.puts("program | set | XLA picks | learned")

    for {set, list} <- [{"searched on", train}, {"held out", test}], program <- list do
      IO.puts(Enum.join([program.name, set, mib(program.pick), mib(peak.(weights, program))], " | "))
    end
  end

  defp features(listing, prep) do
    position = prep.names |> Enum.with_index() |> Map.new()
    own = Enum.map(prep.names, fn name -> {max(length(Map.get(prep.users, name, [])) - 1, 0), prep.bytes[name]} end)

    masks =
      Enum.reduce(listing, %{}, fn i, acc ->
        Map.put(acc, i.name, Enum.reduce(prep.operands[i.name], 1 <<< position[i.name], fn operand, mask -> mask ||| acc[operand] end))
      end)

    xla = stats(listing)

    raw =
      Map.new(listing, fn i ->
        {readers, bytes} =
          masks[i.name]
          |> Integer.digits(2)
          |> Enum.reverse()
          |> Enum.zip(own)
          |> Enum.reduce({0, 0}, fn
            {1, {readers, bytes}}, {all_readers, all_bytes} -> {all_readers + readers, all_bytes + bytes}
            _, acc -> acc
          end)

        {extra, size} = Map.get(xla, i.name, {0, 0})
        {i.name, [readers, bytes, prep.bytes[i.name], length(Map.get(prep.users, i.name, [])), extra, size]}
      end)

    # Each number is divided by its largest value in the program, so weights
    # mean the same thing on small and large programs.
    largest = raw |> Map.values() |> Enum.zip_with(&Enum.max/1) |> Enum.map(&max(&1, 1))
    Map.new(raw, fn {name, values} -> {name, Enum.zip_with(values, largest, &(&1 / &2))} end)
  end
  # One line per file: the peak of each of XLA's three schedulers, which of
  # them the dump's order is, and the peak of each candidate order.
  defp table(files) do
    IO.puts(Enum.join(["program", "instr" | @xla_rules] ++ ["dump", "XLA picks" | @candidate_rules] ++ ["cheap best", "exact", "seconds"], " | "))

    for file <- files do
      started = System.monotonic_time(:millisecond)
      instructions = parse(file)
      by_name = Map.new(instructions, &{&1.name, &1})
      file_order = Enum.map(instructions, & &1.name)
      pre = String.replace_suffix(file, ".txt", ".pre.txt")
      listing = if File.exists?(pre), do: parse(pre), else: instructions
      stats = stats(listing)
      prep = prepare(listing, by_name)

      run = fn rule ->
        {order, _} = order_for(rule, instructions, by_name, stats, listing, file_order, prep)
        {peak, _area} = score(valid!(order, by_name), prep)
        {order, peak}
      end

      xla = Map.new(@xla_rules, &{&1, run.(&1)})
      {_, dump_peak} = run.("file")
      {_, pick_peak} = run.("pick")
      candidates = Enum.map(@candidate_rules, &elem(run.(&1), 1))
      cheap = [pick_peak | for({rule, peak} <- Enum.zip(@candidate_rules, candidates), rule in @cheap_rules, do: peak)] |> Enum.min()

      exact =
        case exact(listing, instructions, by_name, prep, Enum.min([pick_peak | candidates]) + 1) do
          nil -> "-"
          order -> order |> valid!(by_name) |> score(prep) |> elem(0) |> mib()
        end

      cells =
        [Path.basename(file, ".txt"), length(instructions)] ++
          Enum.map(@xla_rules, &mib(elem(xla[&1], 1))) ++
          [mib(dump_peak), mib(pick_peak)] ++
          Enum.map(candidates, &mib/1) ++ [mib(cheap), exact, div(System.monotonic_time(:millisecond) - started, 1000)]

      IO.puts(Enum.join(cells, " | "))
    end
  end

  # The search methods start from the order XLA would pick today, the
  # cheapest of its three schedulers.
  defp order_for(rule, instructions, by_name, stats, listing, file_order, prep) do
    plain = fn rule -> elem(order_for(rule, instructions, by_name, stats, listing, file_order, prep), 0) end
    pick = fn -> @xla_rules |> Enum.map(plain) |> Enum.min_by(&score(&1, prep)) end

    case rule do
      "file" -> {file_order, %{}}
      "post" -> {Enum.map(listing, & &1.name), %{}}
      "list" -> {list_schedule(listing, by_name), %{}}
      "pick" -> {pick.(), %{}}
      "sethi" -> dfs(instructions, by_name, sethi(listing, by_name))
      "honest" -> dfs(instructions, by_name, by_history(listing, prep, :most))
      "small" -> dfs(instructions, by_name, by_history(listing, prep, :least))
      "frontend" -> {resequence(Enum.sort_by(prep.names, &creation_number/1), by_name), %{}}
      "outputs" -> {eager(plain.("small"), by_name, prep, true), %{}}
      "segments" -> {segments(@cheap_rules |> Enum.map(plain) |> Enum.min_by(&score(&1, prep)), listing, by_name, prep), %{}}
      "bfs" -> {bfs(prep), %{}}
      "ahead" -> {ahead(prep), %{}}
      "anneal" -> {anneal(pick.(), instructions, by_name, prep, 600), %{}}
      "random" -> {random(instructions, by_name, prep, 200), %{}}
      "eager" -> {eager(pick.(), by_name, prep), %{}}
      "lazy" -> {lazy(pick.(), instructions, by_name), %{}}
      "slack" -> {eager(lazy(plain.("list"), instructions, by_name), by_name, prep), %{}}
      "local" -> {local(pick.(), by_name, prep, 3, 400), %{}}
      "repair" -> {repair(pick.(), by_name, prep, 200), %{}}
      "genetic" -> {genetic(Enum.map(~w(pick xla reverse given_rev sethi), plain), instructions, by_name, prep, 30, 25), %{}}
      _ -> dfs(instructions, by_name, comparison(rule, stats))
    end
  end

  defp detail(opts, files) do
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

      {order, parents} = order_for(rule, instructions, by_name, stats, listing, file_order, prepare(listing, by_name))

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
        arrange = comparison(rule, stats)
        root = Enum.find(instructions, & &1.root?)

        Enum.reduce_while(1..400, root.name, fn _, name ->
          children = by_name[name].operands |> Enum.uniq() |> arrange.()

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
                gte = %{name: element, type: {:member, name, member}, opcode: "get-tuple-element", operands: [name], refs: [{name, member}], control: [], root?: false, bytes: 0}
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

  # `arrange` puts the operands of one instruction in visiting order.
  def dfs(instructions, by_name, arrange) do
    used = instructions |> Enum.flat_map(&(&1.operands ++ &1.control)) |> MapSet.new()
    root = Enum.find(instructions, & &1.root?)
    unreachable = for i <- instructions, not i.root?, not MapSet.member?(used, i.name), do: i.name

    {order, _state, parents} =
      Enum.reduce(unreachable ++ [root.name], {[], %{}, %{}}, fn start, acc -> walk([start], by_name, arrange, acc) end)

    {Enum.reverse(order), parents}
  end

  defp walk([], _by_name, _arrange, acc), do: acc

  defp walk([name | stack], by_name, arrange, {order, state, parents}) do
    case Map.get(state, name) do
      :visited ->
        walk(stack, by_name, arrange, {order, state, parents})

      :visiting ->
        walk(stack, by_name, arrange, {[name | order], Map.put(state, name, :visited), parents})

      nil ->
        i = Map.fetch!(by_name, name)
        children = Enum.reject(i.operands ++ i.control, &(Map.get(state, &1) == :visited))
        children = arrange.(children)
        parents = Enum.reduce(children, parents, &Map.put(&2, &1, name))
        walk(children ++ [name | stack], by_name, arrange, {order, Map.put(state, name, :visiting), parents})
    end
  end

  defp comparison(rule, stats) do
    by = fn key -> fn children -> Enum.sort_by(children, key) end end

    case rule do
      "xla" -> by.(fn name -> {extra, size} = stats[name]; {-extra, -size, name} end)
      "users" -> by.(fn name -> {extra, _} = stats[name]; {-extra, name} end)
      "bytes" -> by.(fn name -> {_, size} = stats[name]; {-size, name} end)
      "reverse" -> by.(fn name -> {extra, size} = stats[name]; {extra, size, name} end)
      # Operands as written, and as written backwards.
      "given" -> & &1
      "given_rev" -> &Enum.reverse/1
    end
  end

  # Candidate: the classic rule for evaluating an expression tree in little
  # memory. Each instruction gets an estimate of the peak needed to compute it
  # as if its operands shared nothing, and the operand whose peak exceeds its
  # own result by the most is visited first.
  defp sethi(listing, by_name) do
    held = fn name ->
      {name, nil} |> sources(by_name) |> Enum.uniq() |> Enum.reject(&(by_name[&1].opcode in @ignored)) |> Enum.map(&by_name[&1].bytes) |> Enum.sum()
    end

    estimates =
      Enum.reduce(listing, %{}, fn i, acc ->
        result = held.(i.name)

        if i.opcode in @ignored do
          Map.put(acc, i.name, {0, 0})
        else
          children = i.operands |> Enum.uniq() |> Enum.map(&Map.fetch!(acc, &1)) |> Enum.sort_by(fn {peak, kept} -> kept - peak end)

          {peak, kept} =
            Enum.reduce(children, {0, 0}, fn {child_peak, child_kept}, {peak, kept} ->
              {max(peak, kept + child_peak), kept + child_kept}
            end)

          Map.put(acc, i.name, {max(peak, kept + i.bytes), result})
        end
      end)

    fn children ->
      Enum.sort_by(children, fn name -> {peak, kept} = estimates[name]; {kept - peak, name} end)
    end
  end

  ## XLA's list scheduler

  def list_schedule(listing, by_name) do
    names = Enum.map(listing, & &1.name)

    users =
      Enum.reduce(listing, %{}, fn i, acc ->
        Enum.reduce(Enum.uniq(i.operands ++ i.control), acc, fn operand, acc -> Map.update(acc, operand, [i.name], &[i.name | &1]) end)
      end)
      |> Map.new(fn {name, list} -> {name, Enum.reverse(list)} end)

    uses = Map.new(listing, fn i -> {i.name, i.refs |> Enum.flat_map(&sources(&1, by_name)) |> Enum.uniq()} end)
    accounted = Map.new(uses, fn {name, values} -> {name, Enum.reject(values, &(by_name[&1].opcode in @ignored))} end)
    root = Enum.find(listing, & &1.root?)

    counts =
      Enum.reduce(listing, %{}, fn i, acc -> Enum.reduce(uses[i.name], acc, &Map.update(&2, &1, 1, fn n -> n + 1 end)) end)

    counts = Enum.reduce(Enum.uniq(sources({root.name, nil}, by_name)), counts, &Map.update(&2, &1, 1, fn n -> n + 1 end))
    waiting = Map.new(listing, fn i -> {i.name, length(Enum.uniq(i.operands ++ i.control))} end)

    priority = fn name, counts ->
      i = by_name[name]

      if effective_scalar?(i, by_name) do
        {:scalar, :scalar}
      else
        freed = accounted[name] |> Enum.filter(&(counts[&1] == 1)) |> Enum.map(&by_name[&1].bytes) |> Enum.sum()
        defined = if i.opcode in @ignored, do: 0, else: i.bytes
        {freed - defined, length(Map.get(users, name, []))}
      end
    end

    add = fn {queue, keys, seq}, name, counts ->
      key = {priority.(name, counts), seq, name}
      {:gb_sets.add(key, queue), Map.put(keys, name, key), seq + 1}
    end

    ready = Enum.reduce(names, {:gb_sets.new(), %{}, 0}, fn name, ready -> if waiting[name] == 0, do: add.(ready, name, counts), else: ready end)
    list_loop(ready, counts, waiting, [], %{by_name: by_name, users: users, uses: uses, priority: priority, add: add})
  end

  defp list_loop({queue, keys, seq}, counts, waiting, order, context) do
    if :gb_sets.is_empty(queue) do
      Enum.reverse(order)
    else
      {{_priority, _seq, best}, queue} = :gb_sets.take_largest(queue)
      keys = Map.delete(keys, best)

      {counts, adjust?} =
        Enum.reduce(context.uses[best], {counts, false}, fn value, {counts, adjust?} ->
          count = counts[value] - 1
          {Map.put(counts, value, count), adjust? or count == 1}
        end)

      {ready, waiting} =
        Enum.reduce(Map.get(context.users, best, []), {{queue, keys, seq}, waiting}, fn user, {ready, waiting} ->
          left = waiting[user] - 1
          waiting = Map.put(waiting, user, left)
          {if(left == 0, do: context.add.(ready, user, counts), else: ready), waiting}
        end)

      ready =
        if adjust? do
          context.by_name[best].operands
          |> Enum.uniq()
          |> Enum.flat_map(&Map.get(context.users, &1, []))
          |> Enum.reduce(ready, fn user, {queue, keys, seq} = ready ->
            case keys do
              %{^user => {old, _, _} = key} ->
                new = context.priority.(user, counts)

                if new == old do
                  ready
                else
                  context.add.({:gb_sets.delete(key, queue), keys, seq}, user, counts)
                end

              _ ->
                ready
            end
          end)
        else
          ready
        end

      list_loop(ready, counts, waiting, [best | order], context)
    end
  end

  # XLA gives an instruction with a one-element array result the highest
  # priority. Atoms sort above integers, so {:scalar, :scalar} is the largest.
  defp effective_scalar?(%{type: {:member, parent, member}}, by_name) do
    case Enum.at(leaf_types(by_name[parent].type), member) do
      nil -> false
      leaf -> one_element?(leaf)
    end
  end

  defp effective_scalar?(%{type: type}, _by_name) do
    case {String.starts_with?(type, "("), leaf_types(type)} do
      {false, [leaf]} -> one_element?(leaf)
      _ -> false
    end
  end

  defp one_element?([_, "token", _]), do: false
  defp one_element?([_, _, dims]), do: dims |> String.split(",", trim: true) |> Enum.all?(&(&1 == "1"))

  ## Bytes alive along an order

  def simulate(order, by_name) do
    index = order |> Enum.with_index() |> Map.new()

    # An order is only worth measuring if it is one XLA could run: every
    # instruction once, after all of its operands and control predecessors.
    if map_size(index) != map_size(by_name) or length(order) != map_size(by_name), do: raise("order does not hold every instruction once")

    for name <- order, i = by_name[name], operand <- i.operands ++ i.control, index[operand] >= index[name] do
      raise "#{name} is placed before its operand #{operand}"
    end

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

  ## A quick evaluator shared by the search methods

  # What each instruction reads, how many readers each value has, and who
  # uses whom, worked out once per program.
  defp prepare(listing, by_name) do
    counted? = fn name -> i = by_name[name]; i.opcode not in @ignored and i.bytes > 0 end
    uses = Map.new(listing, fn i -> {i.name, i.refs |> Enum.flat_map(&sources(&1, by_name)) |> Enum.uniq() |> Enum.filter(counted?)} end)
    root = Enum.find(listing, & &1.root?)
    live_out = {root.name, nil} |> sources(by_name) |> Enum.uniq() |> Enum.filter(counted?)

    counts =
      Enum.reduce(listing, %{}, fn i, acc -> Enum.reduce(uses[i.name], acc, &Map.update(&2, &1, 1, fn n -> n + 1 end)) end)

    counts = Enum.reduce(live_out, counts, &Map.update(&2, &1, 1, fn n -> n + 1 end))

    users =
      Enum.reduce(listing, %{}, fn i, acc ->
        Enum.reduce(Enum.uniq(i.operands ++ i.control), acc, fn operand, acc -> Map.update(acc, operand, [i.name], &[i.name | &1]) end)
      end)
      |> Map.new(fn {name, list} -> {name, Enum.reverse(list)} end)

    %{
      uses: uses,
      counts: counts,
      users: users,
      live_out: MapSet.new(live_out),
      bytes: Map.new(listing, fn i -> {i.name, if(counted?.(i.name), do: i.bytes, else: 0)} end),
      operands: Map.new(listing, fn i -> {i.name, Enum.uniq(i.operands ++ i.control)} end),
      names: Enum.map(listing, & &1.name),
      root: root.name
    }
  end

  # {peak, area}: the most bytes alive at once, then the sum of bytes alive
  # over all steps, which separates orders with the same peak.
  defp score(order, prep) do
    {_, peak, area, _} =
      Enum.reduce(order, {0, 0, 0, prep.counts}, fn name, {alive, peak, area, counts} ->
        alive = alive + prep.bytes[name]
        peak = max(peak, alive)
        alive = if prep.bytes[name] > 0 and not Map.has_key?(prep.counts, name), do: alive - prep.bytes[name], else: alive

        {alive, counts} =
          Enum.reduce(prep.uses[name], {alive, counts}, fn value, {alive, counts} ->
            left = counts[value] - 1
            {if(left == 0, do: alive - prep.bytes[value], else: alive), Map.put(counts, value, left)}
          end)

        {alive, peak, area + alive, counts}
      end)

    {peak, area}
  end

  defp valid!(order, by_name) do
    index = order |> Enum.with_index() |> Map.new()
    if map_size(index) != map_size(by_name) or length(order) != map_size(by_name), do: raise("order does not hold every instruction once")

    for name <- order, i = by_name[name], operand <- i.operands ++ i.control, index[operand] >= index[name] do
      raise "#{name} is placed before its operand #{operand}"
    end

    order
  end

  # A depth-first order that visits the operands of each instruction by
  # ascending key. Every map of keys gives a valid order, which makes keys a
  # convenient thing to search over.
  defp decode(keys, instructions, by_name) do
    {order, _} = dfs(instructions, by_name, fn children -> Enum.sort_by(children, &{Map.get(keys, &1, 0), &1}) end)
    order
  end

  defp keys_of(order), do: order |> Enum.with_index() |> Map.new()

  ## Candidate: eager freeing

  # Follows `order`, but runs an instruction as soon as its operands exist
  # when it would free more than it creates. Instructions that create nothing
  # are run as soon as they can be.
  #
  # With `outputs?` an instruction that only the program's result reads is
  # also run as soon as it can be. In a gradient these are the weight
  # gradients, so this is the rule "finish each output early" stated without
  # knowing what a gradient is.
  defp eager(order, by_name, prep, outputs? \\ false) do
    final = MapSet.new(Map.get(prep.operands, prep.root, []))
    only_result = if outputs?, do: MapSet.new(for(name <- prep.names, Map.get(prep.users, name, []) |> Enum.all?(&MapSet.member?(final, &1) or &1 == prep.root), Map.has_key?(prep.users, name), do: name)), else: MapSet.new()
    state = %{placed: MapSet.new(), out: [], counts: prep.counts, early: only_result}
    state = Enum.reduce(order, state, fn name, state -> if MapSet.member?(state.placed, name), do: state, else: place(name, state, by_name, prep) end)
    Enum.reverse(state.out)
  end

  defp place(name, state, by_name, prep) do
    counts = Enum.reduce(prep.uses[name], state.counts, &Map.update!(&2, &1, fn n -> n - 1 end))
    state = %{state | placed: MapSet.put(state.placed, name), out: [name | state.out], counts: counts}
    nearby = Map.get(prep.users, name, []) ++ Enum.flat_map(prep.operands[name], &Map.get(prep.users, &1, []))

    Enum.reduce(nearby, state, fn candidate, state ->
      ready? = not MapSet.member?(state.placed, candidate) and Enum.all?(prep.operands[candidate], &MapSet.member?(state.placed, &1))

      if ready? and candidate != prep.root and
           (prep.bytes[candidate] == 0 or MapSet.member?(state.early, candidate) or frees(candidate, state, prep) > prep.bytes[candidate]) do
        place(candidate, state, by_name, prep)
      else
        state
      end
    end)
  end

  defp frees(name, state, prep) do
    prep.uses[name] |> Enum.filter(&(state.counts[&1] == 1)) |> Enum.map(&prep.bytes[&1]) |> Enum.sum()
  end

  ## Candidates: depth-first with counters that count each instruction once

  # XLA's counters add up operands' counters, so an instruction reachable by
  # two paths is counted twice, and both are capped. Here each instruction's
  # history is the set of instructions it depends on: the first key is the
  # extra readers in that set, the second its bytes. `:most` visits the
  # operand with the largest history first, as XLA intends; `:least` the
  # smallest.
  defp by_history(listing, prep, direction) do
    position = prep.names |> Enum.with_index() |> Map.new()

    weights =
      prep.names
      |> Enum.map(fn name -> {max(length(Map.get(prep.users, name, [])) - 1, 0), prep.bytes[name]} end)

    masks =
      Enum.reduce(listing, %{}, fn i, acc ->
        mask = Enum.reduce(prep.operands[i.name], 1 <<< position[i.name], fn operand, mask -> mask ||| acc[operand] end)
        Map.put(acc, i.name, mask)
      end)

    history =
      Map.new(masks, fn {name, mask} ->
        {readers, bytes} =
          mask
          |> Integer.digits(2)
          |> Enum.reverse()
          |> Enum.zip(weights)
          |> Enum.reduce({0, 0}, fn
            {1, {readers, bytes}}, {all_readers, all_bytes} -> {all_readers + readers, all_bytes + bytes}
            _, acc -> acc
          end)

        {name, {readers, bytes}}
      end)

    sign = if direction == :most, do: -1, else: 1
    fn children -> Enum.sort_by(children, fn name -> {readers, bytes} = history[name]; {sign * readers, sign * bytes, name} end) end
  end

  ## Candidate: the order instructions were created in

  # Instruction names end in a number that grows as instructions are
  # created, so sorting by it approximates the order the frontend wrote the
  # program in. Instructions that XLA's passes created later get later
  # numbers, which is where this departs from the real frontend order.
  defp creation_number(name) do
    case Regex.run(~r/\.(\d+)(?:#\d+)?$/, name) do
      [_, digits] -> String.to_integer(digits)
      nil -> 0
    end
  end

  # Runs the names in the given sequence, each one after whatever it still
  # needs. Any sequence gives a valid order.
  defp resequence(starts, by_name) do
    {order, _state, _} = Enum.reduce(starts, {[], %{}, %{}}, fn start, acc -> walk([start], by_name, & &1, acc) end)
    Enum.reverse(order)
  end

  ## Candidate: cut the order at quiet points and solve the busy parts exactly

  # The order is cut where few bytes are alive, into parts of 12 to 24
  # instructions that create bytes. Each part whose own peak is near the
  # program's is solved exactly with everything outside it fixed.
  defp segments(order, listing, by_name, prep) do
    real? = fn name -> prep.bytes[name] > 0 and by_name[name].opcode != "tuple" end
    rows = trace(order, prep)
    peak = rows |> Enum.map(&elem(&1, 1)) |> Enum.max()
    chunks = cut(Enum.map(rows, fn {name, during, left} -> {name, during, left, real?.(name)} end), [])

    {chunks, _} =
      Enum.reduce(Enum.with_index(chunks), {Enum.map(chunks, fn chunk -> Enum.map(chunk, &elem(&1, 0)) end), 0}, fn {chunk, k}, {names, live} ->
        chunk_peak = chunk |> Enum.map(&elem(&1, 1)) |> Enum.max()
        {_, _, left, _} = List.last(chunk)

        if chunk_peak * 10 < peak * 8 do
          {names, left}
        else
          prefix = names |> Enum.take(k) |> Enum.concat()
          suffix = names |> Enum.drop(k + 1) |> Enum.concat()
          mine = Enum.at(names, k)
          kept = Enum.reduce(suffix, prep.live_out, fn name, kept -> Enum.reduce(prep.uses[name], kept, &MapSet.put(&2, &1)) end)

          case solve(Enum.filter(mine, real?), live, kept, chunk_peak, listing, prep) do
            nil ->
              {names, left}

            sequence ->
              rest = Enum.reject(mine, real?)
              replaced = (prefix ++ sequence ++ rest) |> resequence(by_name) |> Enum.drop(length(prefix))
              {List.replace_at(names, k, replaced), left}
          end
        end
      end)

    candidate = chunks |> Enum.concat() |> resequence(by_name)
    Enum.min_by([order, candidate, eager(candidate, by_name, prep)], &score(&1, prep))
  end

  defp cut(items, acc) do
    real = for {{_, _, _, true}, k} <- Enum.with_index(items), do: k

    if length(real) <= 24 do
      Enum.reverse([items | acc])
    else
      {low, high} = {Enum.at(real, 11), Enum.at(real, 23)}
      {_, at} = items |> Enum.with_index() |> Enum.slice(low..high) |> Enum.min_by(fn {{_, _, left, _}, _} -> left end)
      {part, rest} = Enum.split(items, at + 1)
      cut(rest, [part | acc])
    end
  end

  # {name, bytes alive while it runs, bytes alive after it} along an order.
  defp trace(order, prep) do
    {rows, _, _} =
      Enum.reduce(order, {[], 0, prep.counts}, fn name, {rows, alive, counts} ->
        during = alive + prep.bytes[name]
        alive = if prep.bytes[name] > 0 and not Map.has_key?(prep.counts, name), do: during - prep.bytes[name], else: during

        {alive, counts} =
          Enum.reduce(prep.uses[name], {alive, counts}, fn value, {alive, counts} ->
            left = counts[value] - 1
            {if(left == 0, do: alive - prep.bytes[value], else: alive), Map.put(counts, value, left)}
          end)

        {[{name, during, alive} | rows], alive, counts}
      end)

    Enum.reverse(rows)
  end

  ## Candidate: breadth-first

  defp bfs(prep) do
    waiting = Map.new(prep.names, &{&1, length(prep.operands[&1])})
    queue = :queue.from_list(for name <- prep.names, waiting[name] == 0, do: name)
    bfs_loop(queue, waiting, [], prep)
  end

  defp bfs_loop(queue, waiting, order, prep) do
    case :queue.out(queue) do
      {:empty, _} ->
        Enum.reverse(order)

      {{:value, name}, queue} ->
        {queue, waiting} =
          Enum.reduce(Map.get(prep.users, name, []), {queue, waiting}, fn user, {queue, waiting} ->
            left = waiting[user] - 1
            {if(left == 0, do: :queue.in(user, queue), else: queue), Map.put(waiting, user, left)}
          end)

        bfs_loop(queue, waiting, [name | order], prep)
    end
  end

  ## Candidate: greedy with one step of lookahead

  # Among the instructions that can run, takes the four that add the fewest
  # bytes, and for each looks at the best instruction to run after it. Runs
  # the one whose pair has the lowest peak, then the lowest total.
  defp ahead(prep) do
    waiting = Map.new(prep.names, &{&1, length(prep.operands[&1])})
    ready = for name <- prep.names, waiting[name] == 0, into: MapSet.new(), do: name
    ahead_loop(ready, waiting, prep.counts, [], prep)
  end

  defp ahead_loop(ready, waiting, counts, order, prep) do
    if MapSet.size(ready) == 0 do
      Enum.reverse(order)
    else
      cost = fn name, counts ->
        freed = prep.uses[name] |> Enum.filter(&(counts[&1] == 1)) |> Enum.map(&prep.bytes[&1]) |> Enum.sum()
        own = if Map.has_key?(prep.counts, name), do: 0, else: prep.bytes[name]
        {prep.bytes[name], prep.bytes[name] - freed - own}
      end

      top = ready |> Enum.map(fn name -> {cost.(name, counts), name} end) |> Enum.sort_by(fn {{_, change}, name} -> {change, name} end) |> Enum.take(4)

      {_, best} =
        top
        |> Enum.map(fn {{during, change}, name} ->
          after_counts = Enum.reduce(prep.uses[name], counts, &Map.update!(&2, &1, fn n -> n - 1 end))
          opened = for user <- Map.get(prep.users, name, []), waiting[user] == 1, do: user
          pool = opened ++ for({_, other} <- top, other != name, do: other)

          follow =
            pool
            |> Enum.map(fn next -> {next_during, next_change} = cost.(next, after_counts); {max(during, change + next_during), change + next_change} end)
            |> Enum.min(fn -> {during, change} end)

          {{follow, name}, name}
        end)
        |> Enum.min()

      counts = Enum.reduce(prep.uses[best], counts, &Map.update!(&2, &1, fn n -> n - 1 end))

      {ready, waiting} =
        Enum.reduce(Map.get(prep.users, best, []), {MapSet.delete(ready, best), waiting}, fn user, {ready, waiting} ->
          left = waiting[user] - 1
          {if(left == 0, do: MapSet.put(ready, user), else: ready), Map.put(waiting, user, left)}
        end)

      ahead_loop(ready, waiting, counts, [best | order], prep)
    end
  end

  ## Candidate: annealing

  # Starts from the keys of a given order, nudges a few keys at a time and
  # keeps the change when the peak drops, or sometimes when it rises a
  # little, less often as the search goes on.
  defp anneal(start, instructions, by_name, prep, steps) do
    :rand.seed(:exsss, {501, 502, 503})
    count = length(start)
    keys = start |> Enum.with_index() |> Map.new(fn {name, index} -> {name, index / count} end)
    first = decode(keys, instructions, by_name)

    {_, _, best, _} =
      Enum.reduce(1..steps, {keys, score(first, prep), first, score(first, prep)}, fn step, {keys, current, best, best_score} ->
        nudged = Map.new(keys, fn {name, key} -> {name, if(:rand.uniform() < 0.02, do: key + :rand.normal() * 0.1, else: key)} end)
        order = decode(nudged, instructions, by_name)
        new = score(order, prep)
        heat = 0.05 * (1 - step / steps) + 1.0e-6
        worse = (elem(new, 0) - elem(current, 0)) / max(elem(current, 0), 1)

        if new <= current or :rand.uniform() < :math.exp(-worse / heat) do
          if new < best_score, do: {nudged, new, order, new}, else: {nudged, new, best, best_score}
        else
          {keys, current, best, best_score}
        end
      end)

    Enum.min_by([start, best], &score(&1, prep))
  end

  ## Candidate: lazy allocation

  # Keeps the relative order of `order` but runs each instruction only when
  # something that reads it is about to run.
  defp lazy(order, instructions, by_name), do: decode(keys_of(order), instructions, by_name)

  ## Candidate: many random orders

  defp random(instructions, by_name, prep, tries) do
    :rand.seed(:exsss, {101, 102, 103})

    1..tries
    |> Enum.map(fn _ ->
      keys = Map.new(prep.names, &{&1, :rand.uniform()})
      order = decode(keys, instructions, by_name)
      {score(order, prep), order}
    end)
    |> Enum.min_by(&elem(&1, 0))
    |> elem(1)
  end

  ## Candidate: genetic search

  # Individuals are maps of keys. The first generation holds the keys of the
  # given starting orders and random ones; each later generation keeps the
  # best fifth and fills up with children that take most keys from one parent
  # and some from another, with a few keys redrawn.
  defp genetic(starts, instructions, by_name, prep, population, generations) do
    :rand.seed(:exsss, {201, 202, 203})
    measure = fn keys -> order = decode(keys, instructions, by_name); {score(order, prep), keys, order} end
    random_keys = fn -> Map.new(prep.names, &{&1, :rand.uniform()}) end
    count = length(prep.names)
    scaled = fn order -> order |> Enum.with_index() |> Map.new(fn {name, index} -> {name, index / count} end) end

    first =
      (Enum.map(starts, scaled) ++ Enum.map(1..population, fn _ -> random_keys.() end))
      |> Enum.take(population)
      |> Enum.map(measure)

    final =
      Enum.reduce(1..generations, first, fn _, generation ->
        ranked = Enum.sort_by(generation, &elem(&1, 0))
        elite = Enum.take(ranked, max(div(population, 5), 2))

        children =
          Enum.map(1..(population - length(elite)), fn _ ->
            {_, main, _} = Enum.random(elite)
            {_, other, _} = Enum.random(Enum.take(ranked, div(population, 2)))

            Map.new(main, fn {name, key} ->
              roll = :rand.uniform()

              cond do
                roll < 0.03 -> {name, :rand.uniform()}
                roll < 0.18 -> {name, other[name]}
                true -> {name, key}
              end
            end)
            |> measure.()
          end)

        elite ++ children
      end)

    final |> Enum.min_by(&elem(&1, 0)) |> elem(2)
  end

  ## Candidates: local search and peak repair

  # Moves `name` and those of its ancestors that sit at or after `position`
  # to `position`, keeping their relative order.
  defp move_early(order, name, position, by_name) do
    index = keys_of(order)
    block = [name] |> reachable(by_name, MapSet.new()) |> Enum.filter(&(index[&1] >= position))
    block_set = MapSet.new(block)
    {before, rest} = Enum.split(order, position)
    before ++ Enum.sort_by(block, &index[&1]) ++ Enum.reject(rest, &MapSet.member?(block_set, &1))
  end

  # Moves `name` to just before its first reader.
  defp move_late(order, name, prep) do
    case Map.get(prep.users, name, []) do
      [] ->
        order

      users ->
        index = keys_of(order)
        first = users |> Enum.map(&index[&1]) |> Enum.min()
        {before, rest} = order |> List.delete(name) |> Enum.split(first - 1)
        before ++ [name | rest]
    end
  end

  defp earliest(order, name, prep) do
    index = keys_of(order)
    prep.operands[name] |> Enum.map(&(index[&1] + 1)) |> Enum.max(fn -> 0 end)
  end

  # Tries, for each instruction in turn, running it as early and as late as
  # its neighbours allow, and keeps a move when the score improves. On large
  # programs a fixed random sample of instructions is tried.
  defp local(order, by_name, prep, sweeps, sample) do
    :rand.seed(:exsss, {301, 302, 303})
    movable = Enum.filter(prep.names, &(prep.bytes[&1] > 0 and by_name[&1].opcode != "tuple"))

    Enum.reduce_while(1..sweeps, {order, score(order, prep)}, fn _, {order, best} ->
      chosen = if length(movable) > sample, do: Enum.take_random(movable, sample), else: movable

      {order, improved} =
        Enum.reduce(chosen, {order, best}, fn name, {order, best} ->
          [move_early(order, name, earliest(order, name, prep), by_name), move_late(order, name, prep)]
          |> Enum.map(&{score(&1, prep), &1})
          |> Enum.min_by(&elem(&1, 0))
          |> then(fn {new, candidate} -> if new < best, do: {candidate, new}, else: {order, best} end)
        end)

      if improved < best, do: {:cont, {order, improved}}, else: {:halt, {order, best}}
    end)
    |> elem(0)
  end

  # Finds the peak and the large values alive there, and tries two moves for
  # each: run its last reader before the peak, or create it after the peak.
  # Takes the best move that improves the score and repeats.
  defp repair(order, by_name, prep, rounds) do
    Enum.reduce_while(1..rounds, {order, score(order, prep)}, fn _, {order, best} ->
      {_peak, step, live} = simulate(order, by_name)
      index = keys_of(order)
      at = Map.new(index, fn {name, position} -> {position, name} end)

      moves =
        live
        |> Enum.sort_by(fn {name, _, _} -> -prep.bytes[name] end)
        |> Enum.take(16)
        |> Enum.flat_map(fn {name, defined, last} ->
          reader = if is_integer(last) and last > step and at[last], do: [move_early(order, at[last], step, by_name)], else: []
          later = if defined < step, do: [move_late(order, name, prep)], else: []
          reader ++ later
        end)
        |> Enum.reject(&(&1 == order))
        |> Enum.map(&{score(&1, prep), &1})

      case Enum.min_by(moves, &elem(&1, 0), fn -> nil end) do
        {new, candidate} when new < best -> {:cont, {candidate, new}}
        _ -> {:halt, {order, best}}
      end
    end)
    |> elem(0)
  end

  ## Exact: dynamic programming over what has run

  # Only instructions that create bytes are decisions; the rest are run just
  # before their first reader. A state is the set of decisions already run,
  # and its value is the lowest peak reachable from it. Gives up (nil) when
  # the program has too many decisions or the table grows too large.
  defp exact(listing, instructions, by_name, prep, bound) do
    real = Enum.filter(prep.names, fn name -> prep.bytes[name] > 0 and by_name[name].opcode != "tuple" end)
    export(real, listing, prep, System.get_env("REPLAY_EXPORT"))

    case solve(real, 0, prep.live_out, bound, listing, prep) do
      nil -> nil
      sequence ->
        order = resequence(sequence ++ [prep.root] ++ Enum.map(instructions, & &1.name), by_name)
        Enum.min_by([order, eager(order, by_name, prep)], &score(&1, prep))
    end
  end

  # The cheapest sequence for the instructions in `real`, given `live` bytes
  # alive before them and the values in `kept` still needed after them, or
  # nil when none is below `bound` or the search grows too large.
  defp solve(real, live, kept, bound, listing, prep) do
    count = length(real)

    if count > 160 do
      nil
    else
      {bit, ancestors, readers} = relations(real, listing, prep)

      nodes =
        real
        |> Enum.with_index()
        |> Enum.map(fn {name, k} ->
          %{k: k, name: name, bit: 1 <<< k, needs: ancestors[name], bytes: prep.bytes[name], reads: [name | Enum.filter(prep.uses[name], &(prep.bytes[&1] > 0))]}
        end)

      _ = bit

      context = %{
        nodes: nodes,
        full: (1 <<< count) - 1,
        readers: readers,
        live_out: kept,
        bytes: prep.bytes,
        table: :ets.new(:exact, [:set, :private]),
        limit: 400_000
      }

      try do
        value = best(0, live, bound, context)
        if value >= bound, do: nil, else: follow(0, live, value, bound, context, [])
      catch
        :too_large -> nil
      after
        :ets.delete(context.table)
      end
    end
  end

  # For the instructions in `real`: a bit each, the bits each instruction
  # must wait for, and the bits that read each value.
  defp relations(real, listing, prep) do
    bit = real |> Enum.with_index() |> Map.new(fn {name, k} -> {name, 1 <<< k} end)

    ancestors =
      Enum.reduce(listing, %{}, fn i, acc ->
        mask =
          Enum.reduce(prep.operands[i.name], 0, fn operand, mask ->
            mask ||| Map.get(bit, operand, 0) ||| acc[operand]
          end)

        Map.put(acc, i.name, mask)
      end)

    readers =
      Enum.reduce(real, %{}, fn name, acc ->
        Enum.reduce(prep.uses[name], acc, fn value, acc -> Map.update(acc, value, bit[name], &(&1 ||| bit[name])) end)
      end)

    {bit, ancestors, readers}
  end

  # Writes the scheduling problem as plain lines for the integer program in
  # sched_ilp.py: "node K BYTES KEPT", "after K J" (K needs J), "read K V".
  defp export(_real, _listing, _prep, nil), do: :ok

  defp export(real, listing, prep, path) do
    {bit, ancestors, _readers} = relations(real, listing, prep)
    index = real |> Enum.with_index() |> Map.new()
    of_mask = fn mask -> for {name, b} <- bit, (mask &&& b) != 0, do: index[name] end

    lines =
      Enum.flat_map(real, fn name ->
        k = index[name]
        kept = if MapSet.member?(prep.live_out, name), do: 1, else: 0

        ["node #{k} #{prep.bytes[name]} #{kept}"] ++
          Enum.map(of_mask.(ancestors[name]), &"after #{k} #{&1}") ++
          for(value <- prep.uses[name], Map.has_key?(index, value), do: "read #{k} #{index[value]}")
      end)

    File.write!(path, Enum.join(lines, "\n") <> "\n")
  end

  defp best(mask, _live, _bound, %{full: full}) when mask == full, do: 0

  defp best(mask, live, bound, context) do
    case :ets.lookup(context.table, mask) do
      [{_, value}] ->
        value

      [] ->
        if :ets.info(context.table, :size) > context.limit, do: throw(:too_large)

        value =
          Enum.reduce(context.nodes, bound, fn node, acc ->
            during = live + node.bytes

            if (mask &&& node.bit) != 0 or (node.needs &&& bnot(mask)) != 0 or during >= acc do
              acc
            else
              next = mask ||| node.bit
              min(acc, max(during, best(next, during - released(node, next, context), bound, context)))
            end
          end)

        :ets.insert(context.table, {mask, value})
        value
    end
  end

  defp released(node, mask, context) do
    node.reads
    |> Enum.filter(fn value -> not MapSet.member?(context.live_out, value) and (Map.get(context.readers, value, 0) &&& bnot(mask)) == 0 end)
    |> Enum.map(&context.bytes[&1])
    |> Enum.sum()
  end

  defp follow(mask, _live, _value, _bound, %{full: full}, acc) when mask == full, do: Enum.reverse(acc)

  defp follow(mask, live, value, bound, context, acc) do
    node =
      Enum.find(context.nodes, fn node ->
        during = live + node.bytes

        (mask &&& node.bit) == 0 and (node.needs &&& bnot(mask)) == 0 and during <= value and
          (fn next -> next == context.full or match?([{_, rest}] when rest <= value, :ets.lookup(context.table, next)) end).(mask ||| node.bit)
      end)

    next = mask ||| node.bit
    follow(next, live + node.bytes - released(node, next, context), value, bound, context, [node.name | acc])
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
