# Usage: elixir summarise_replay.exs TABLE...
#
# Reads tables written by `replay_schedulers.exs --table` and, for every
# candidate order, counts the graphs where it is better, equal or worse than
# the cheapest of XLA's three schedulers. "As a fourth" is the mean of
# min(candidate, XLA's pick) / XLA's pick: what adding the candidate beside
# XLA's three would do to the chosen peak.

rows =
  for path <- System.argv() do
    [header | lines] = path |> File.read!() |> String.split("\n", trim: true) |> Enum.filter(&String.contains?(&1, " | "))
    columns = String.split(header, " | ")
    for line <- lines, do: columns |> Enum.zip(String.split(line, " | ")) |> Map.new()
  end
  |> List.flatten()

number = fn text ->
  case Float.parse(text) do
    {value, _} -> value
    :error -> nil
  end
end

family = fn row -> row["program"] |> String.split("_") |> Enum.drop(-1) |> Enum.join("_") end
skip = ~w(program instr post list xla dump seconds exact) ++ ["XLA picks", "cheap best"]
rules = rows |> hd() |> Map.keys() |> Enum.reject(&(&1 in skip))
round3 = &Float.round(&1 * 1.0, 3)

report = fn label, rows ->
  solved = Enum.filter(rows, &number.(&1["exact"]))

  gap =
    case solved do
      [] -> "-"
      _ -> round3.(Enum.sum(Enum.map(solved, &(number.(&1["XLA picks"]) / number.(&1["exact"])))) / length(solved))
    end

  IO.puts("\n#{label}: #{length(rows)} graphs, exact optimum known for #{length(solved)}, XLA's pick over the optimum on those: #{gap}")
  IO.puts("  rule       better equal worse   mean   worst  as a fourth  optimal")

  lines =
    for rule <- rules do
      ratios = Enum.map(rows, &(number.(&1[rule]) / number.(&1["XLA picks"])))
      # The replay's accounting differs slightly from XLA's simulator, so
      # MARGIN (default 0.0001) sets how far apart two peaks must be to count.
      margin = "MARGIN" |> System.get_env("0.0001") |> String.to_float()
      better = Enum.count(ratios, &(&1 < 1 - margin))
      worse = Enum.count(ratios, &(&1 > 1 + margin))
      fourth = Enum.sum(Enum.map(ratios, &min(&1, 1.0))) / length(ratios)
      optimal = Enum.count(solved, &(number.(&1[rule]) <= number.(&1["exact"]) * 1.0001))
      {fourth, rule, better, length(ratios) - better - worse, worse, Enum.sum(ratios) / length(ratios), Enum.max(ratios), optimal}
    end

  for {fourth, rule, better, equal, worse, mean, worst, optimal} <- Enum.sort(lines) do
    cells = [better, equal, worse, round3.(mean), round3.(worst), round3.(fourth), "#{optimal}/#{length(solved)}"]
    IO.puts("  " <> String.pad_trailing(rule, 10) <> Enum.map_join(cells, "", &String.pad_leading(to_string(&1), 8)))
  end
end

report.("all", rows)
for {name, group} <- Enum.group_by(rows, family) |> Enum.sort(), do: report.(name, group)
