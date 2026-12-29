# Usage: elixir summarise.exs PROBE_OUTPUT...
#
# Reads the TSV lines sched_probe prints and compares each candidate with the
# cheapest of XLA's three schedulers, per family of graphs (the file name up
# to the last underscore).

candidates = [
  {"smallest history", 3},
  {"smallest history, eager", 4},
  {"list, lazy, eager", 5},
  {"local from XLA's pick", 6},
  {"local from best of four", 7},
  {"backward, eager", 8},
  {"repair from best of five", 9}
]

# The lower bound sched_probe prints for each file.
bounds =
  for path <- System.argv(), "BOUND\t" <> line <- File.stream!(path), into: %{} do
    [file, bound, _ms] = String.split(String.trim(line), "\t")
    {Path.basename(file, ".txt"), bound |> Float.parse() |> elem(0)}
  end

rows =
  for path <- System.argv(),
      "TSV\t" <> line <- File.stream!(path),
      [file, count | values] = String.split(String.trim(line), "\t"),
      {peaks, times} = Enum.split(values, div(length(values), 2)),
      Enum.all?(peaks, &(Float.parse(&1) != :error)) do
    name = Path.basename(file, ".txt")
    family = name |> String.split("_") |> Enum.drop(-1) |> Enum.join("_")
    number = fn text -> text |> Float.parse() |> elem(0) end

    %{
      name: name,
      family: family,
      count: String.to_integer(count),
      peaks: Enum.map(peaks, number),
      times: Enum.map(times, number)
    }
  end

IO.puts("#{length(rows)} graphs\n")
round2 = &Float.round(&1 * 1.0, 2)

for {family, rows} <- Enum.group_by(rows, & &1.family) |> Enum.sort() do
  IO.puts("#{family} (#{length(rows)} graphs, #{Enum.min_by(rows, & &1.count).count} to #{Enum.max_by(rows, & &1.count).count} instructions)")

  for {label, column} <- candidates do
    ratios =
      for row <- rows do
        xla = row.peaks |> Enum.take(3) |> Enum.min()
        {Enum.at(row.peaks, column) / xla, row.name, xla, Enum.at(row.peaks, column)}
      end

    worse = Enum.count(ratios, fn {ratio, _, _, _} -> ratio > 1.0001 end)
    better = Enum.count(ratios, fn {ratio, _, _, _} -> ratio < 0.9999 end)
    {worst, worst_name, worst_xla, worst_peak} = Enum.max(ratios)
    {best, best_name, best_xla, best_peak} = Enum.min(ratios)
    mean = Enum.sum(Enum.map(ratios, &elem(&1, 0))) / length(ratios)

    IO.puts(
      "  #{String.pad_trailing(label, 24)} better #{better}, equal #{length(ratios) - worse - better}, worse #{worse}; " <>
        "mean ratio #{round2.(mean)}; best #{round2.(best)} (#{best_name}: #{best_peak} vs #{best_xla}); " <>
        "worst #{round2.(worst)} (#{worst_name}: #{worst_peak} vs #{worst_xla})"
    )
  end

  wins = rows |> Enum.map(fn row -> row.peaks |> Enum.take(3) |> Enum.with_index() |> Enum.min() |> elem(1) end) |> Enum.frequencies()
  IO.puts("  XLA's pick came from: list #{wins[0] || 0}, dfs #{wins[1] || 0}, post-order #{wins[2] || 0}\n")
end

# Five candidates: XLA's three, list-lazy-eager and backward-eager.
five = fn row -> Enum.min(Enum.take(row.peaks, 3) ++ [Enum.at(row.peaks, 5), Enum.at(row.peaks, 8)]) end
pick = fn row -> row.peaks |> Enum.take(3) |> Enum.min() end
repaired = fn row -> Enum.at(row.peaks, 9) end
gated? = fn row -> five.(row) <= Map.get(bounds, row.name, 0.0) * 1.0001 end

IO.puts("All #{length(rows)} graphs")
IO.puts("  best of five below XLA's pick on #{Enum.count(rows, &(five.(&1) < pick.(&1) * 0.9999))}, mean ratio #{round2.(Enum.sum(Enum.map(rows, &(five.(&1) / pick.(&1)))) / length(rows))}")
IO.puts("  repair below the best of five on #{Enum.count(rows, &(repaired.(&1) < five.(&1) * 0.9999))}, mean ratio to XLA's pick #{round2.(Enum.sum(Enum.map(rows, &(repaired.(&1) / pick.(&1)))) / length(rows))}")
skipped = Enum.filter(rows, gated?)
IO.puts("  best of five already at the lower bound on #{length(skipped)}; repair found a gain on #{Enum.count(skipped, &(repaired.(&1) < five.(&1) * 0.9999))} of those\n")

IO.puts("Milliseconds to choose an order (list, dfs, post-order, smallest, smallest eager, list lazy eager, local, local from four, backward eager, repair from five)")

for row <- Enum.sort_by(rows, & &1.count) |> Enum.take(-12) do
  IO.puts("  #{String.pad_trailing(row.name, 22)} #{String.pad_leading(Integer.to_string(row.count), 7)} instr  " <> Enum.map_join(row.times, "  ", &(&1 |> round2.() |> to_string() |> String.pad_leading(10))))
end
