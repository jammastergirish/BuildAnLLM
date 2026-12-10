"use client";

import {
  Line,
  LineChart as RechartsLineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
  Label,
  ReferenceLine,
} from "recharts";

// A labelled vertical line, e.g. where the RL marker was switched.
export type ReferenceMark = { x: number; label: string };

export type LineSeries = {
  dataKey: string;
  name: string;
  color: string;
  // Thicker lines read from the back of a room. Default 2.
  width?: number;
};

type AxisDomainValue = number | "dataMin" | "dataMax" | "auto";
type AxisDomain = [AxisDomainValue, AxisDomainValue];

// A "dataMax" domain puts a tick at the raw maximum (e.g. 10.85427188873291),
// so round tick labels to three significant figures.
const formatTick = (value: number) =>
  Number.isInteger(value)
    ? String(value)
    : String(Number(value.toPrecision(3)));

export default function LineChart({
  data,
  lines,
  xKey,
  xLabel,
  yLabel,
  xDomain,
  yDomain,
  referenceLines = [],
}: {
  data: Array<Record<string, number>>;
  lines: LineSeries[];
  xKey: string;
  xLabel?: string;
  yLabel?: string;
  xDomain?: AxisDomain;
  yDomain?: AxisDomain;
  referenceLines?: ReferenceMark[];
}) {
  const legendAtTop = Boolean(xLabel);
  const margin = {
    top: legendAtTop ? 28 : 8,
    right: 16,
    left: yLabel ? 24 : 0,
    bottom: xLabel ? 24 : 0,
  };

  return (
    <div style={{ width: "100%", height: 260 }}>
      <ResponsiveContainer>
        <RechartsLineChart data={data} margin={margin}>
          <XAxis
            dataKey={xKey}
            type="number"
            // Recharts rounds an unspecified maximum up to a tidy number, so a
            // 6-layer chart would run to 8. End the axis at the last data point.
            domain={xDomain ?? [0, "dataMax"]}
            allowDataOverflow={Boolean(xDomain)}
            tickFormatter={formatTick}
            stroke="var(--chart-axis)"
            tick={{
              fontSize: 12,
              fill: "var(--chart-text)",
              fontFamily:
                "var(--font-mono), IBM Plex Mono, SFMono-Regular, Menlo, monospace",
            }}
            tickLine={{ stroke: "var(--chart-axis)" }}
            axisLine={{ stroke: "var(--chart-axis)" }}
          >
            {xLabel && (
              <Label
                value={xLabel}
                position="insideBottom"
                offset={-6}
                fill="var(--chart-text)"
              />
            )}
          </XAxis>
          <YAxis
            type="number"
            domain={yDomain}
            allowDataOverflow={Boolean(yDomain)}
            tickFormatter={formatTick}
            stroke="var(--chart-axis)"
            tick={{
              fontSize: 12,
              fill: "var(--chart-text)",
              fontFamily:
                "var(--font-mono), IBM Plex Mono, SFMono-Regular, Menlo, monospace",
            }}
            tickLine={{ stroke: "var(--chart-axis)" }}
            axisLine={{ stroke: "var(--chart-axis)" }}
          >
            {yLabel && (
              <Label
                value={yLabel}
                angle={-90}
                position="insideLeft"
                offset={-8}
                fill="var(--chart-text)"
              />
            )}
          </YAxis>
          <Tooltip
            contentStyle={{
              background: "var(--tooltip-bg)",
              border: "1px solid var(--stroke-strong)",
              color: "var(--ink-1)",
              fontSize: 12,
              fontFamily:
                "var(--font-mono), IBM Plex Mono, SFMono-Regular, Menlo, monospace",
            }}
            labelStyle={{ color: "var(--ink-1)" }}
            itemStyle={{ color: "var(--ink-1)" }}
          />
          <Legend
            verticalAlign={legendAtTop ? "top" : "bottom"}
            wrapperStyle={{
              color: "var(--chart-text)",
              fontSize: 12,
              fontFamily:
                "var(--font-mono), IBM Plex Mono, SFMono-Regular, Menlo, monospace",
              paddingTop: legendAtTop ? 4 : 0,
            }}
          />
          {lines.map((line) => (
            <Line
              key={line.dataKey}
              type="monotone"
              dataKey={line.dataKey}
              name={line.name}
              stroke={line.color}
              strokeWidth={line.width ?? 2}
              dot={false}
              // A series measured only now and then (e.g. every 50 updates)
              // has gaps between its points; draw straight across them.
              connectNulls
            />
          ))}
          {referenceLines.map((mark) => (
            <ReferenceLine
              key={`${mark.x}-${mark.label}`}
              x={mark.x}
              stroke="var(--ink-1)"
              strokeDasharray="6 4"
              strokeWidth={2}
              label={{ value: mark.label, position: "insideTopRight", fill: "var(--ink-1)", fontSize: 14 }}
            />
          ))}
        </RechartsLineChart>
      </ResponsiveContainer>
    </div>
  );
}
