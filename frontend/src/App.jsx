
import { useMemo, useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
} from "recharts";
import "./index.css";

const API_URL =
  "http://127.0.0.1:8000/api/v1/bearings/process-telemetry";

const datasets = {
  set1: "IMS Dataset — Test 1",
  set2: "IMS Dataset — Test 2",
  set3: "IMS Dataset — Test 3",
};

const DATASET_DIRECTORIES = {
  set1: "data/raw/IMS/IMS/1st_test",
  set2: "data/raw/IMS/IMS/2nd_test",
  set3: "data/raw/IMS/IMS/3rd_test/4th_test/txt",
};

// --------------------------------------------------
// SIDEBAR TABS
// --------------------------------------------------

const navigationTabs = [
  { id: "dashboard", label: "Dashboard", icon: "◫" },
  { id: "monitoring", label: "Bearing Monitoring", icon: "◉" },
  { id: "anomaly", label: "Anomaly Detection", icon: "⌁" },
  { id: "alerts", label: "Maintenance Alerts", icon: "⚑" },
];

// --------------------------------------------------
// STATUS BADGE
// --------------------------------------------------

function StatusBadge({ status }) {
  const styles = {
    Healthy:
      "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
    Warning:
      "bg-amber-500/15 text-amber-400 border-amber-500/30",
    Critical:
      "bg-red-500/15 text-red-400 border-red-500/30",
    "Insufficient Data":
      "bg-slate-500/15 text-slate-400 border-slate-500/30",
    Unavailable:
      "bg-slate-500/15 text-slate-400 border-slate-500/30",
  };

  return (
    <span
      className={`px-3 py-1 rounded-full text-xs font-semibold border ${
        styles[status] || styles.Unavailable
      }`}
    >
      {status || "Unavailable"}
    </span>
  );
}

// --------------------------------------------------
// METRIC CARD
// --------------------------------------------------

function Metric({ label, value, suffix = "" }) {
  return (
    <div className="bg-slate-800/70 rounded-xl p-3">
      <p className="text-xs text-slate-400">{label}</p>

      <p className="text-xl font-semibold mt-1">
        {value ?? "—"}
        {value !== null && value !== undefined ? suffix : ""}
      </p>
    </div>
  );
}

// --------------------------------------------------
// BEARING CARD
// --------------------------------------------------

function BearingCard({ bearing, selected, onClick }) {
  const rate = bearing.max_rolling_anomaly_rate ?? 0;

  const barColor =
    bearing.status === "Critical"
      ? "bg-red-500"
      : bearing.status === "Warning"
      ? "bg-amber-400"
      : bearing.status === "Healthy"
      ? "bg-emerald-400"
      : "bg-slate-500";

  return (
    <button
      onClick={onClick}
      className={`text-left w-full rounded-2xl border p-5 transition ${
        selected
          ? "border-cyan-400 bg-cyan-400/10"
          : "border-slate-700 bg-slate-900 hover:border-slate-500"
      }`}
    >
      <div className="flex justify-between items-center gap-2">
        <div>
          <p className="text-sm text-slate-400">
            Virtual Bearing
          </p>

          <h3 className="text-2xl font-bold mt-1">
            {bearing.bearing_id}
          </h3>
        </div>

        <StatusBadge status={bearing.status} />
      </div>

      <div className="mt-6">
        <div className="flex justify-between text-sm mb-2">
          <span className="text-slate-400">
            Maximum anomaly rate
          </span>

          <span className="font-semibold">
            {rate}%
          </span>
        </div>

        <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
          <div
            className={`h-full rounded-full ${barColor}`}
            style={{
              width: `${Math.min(Math.max(rate, 0), 100)}%`,
            }}
          />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 mt-5">
        <div>
          <p className="text-xs text-slate-500">
            Consecutive anomalies
          </p>

          <p className="text-lg font-semibold">
            {bearing.max_consecutive_anomalies ?? "—"}
          </p>
        </div>

        <div>
          <p className="text-xs text-slate-500">
            Anomalous sensors
          </p>

          <p className="text-lg font-semibold">
            {bearing.anomaly_sensor_count ?? 0}/
            {bearing.available_sensor_count ?? 0}
          </p>
        </div>
      </div>

      <p className="text-xs text-slate-500 mt-5">
        Updated:{" "}
        {bearing.last_updated
          ? new Date(bearing.last_updated).toLocaleString()
          : "—"}
      </p>
    </button>
  );
}

// --------------------------------------------------
// BEARING DETAIL PANEL
// --------------------------------------------------

function BearingDetails({ bearing }) {
  if (!bearing) {
    return (
      <div className="panel p-8 text-center text-slate-400">
        Select a bearing to inspect its condition.
      </div>
    );
  }

  return (
    <div className="panel p-6">
      <div className="flex flex-wrap justify-between gap-3 items-center">
        <div>
          <p className="text-sm text-slate-400">
            Bearing inspection
          </p>

          <h2 className="text-2xl font-bold mt-1">
            {bearing.bearing_id}
          </h2>
        </div>

        <StatusBadge status={bearing.status} />
      </div>

      <div className="grid grid-cols-2 md:grid-cols-3 gap-3 mt-6">
        <Metric
          label="Mean anomaly rate"
          value={bearing.mean_rolling_anomaly_rate}
          suffix="%"
        />

        <Metric
          label="Maximum anomaly rate"
          value={bearing.max_rolling_anomaly_rate}
          suffix="%"
        />

        <Metric
          label="Consecutive anomalies"
          value={bearing.max_consecutive_anomalies}
        />

        <Metric
          label="Available sensors"
          value={bearing.available_sensor_count}
        />

        <Metric
          label="Anomalous sensors"
          value={bearing.anomaly_sensor_count}
        />

        <Metric
          label="Time since last normal"
          value={bearing.minutes_since_last_normal}
          suffix=" min"
        />
      </div>

      <div className="mt-6">
        <h3 className="font-semibold mb-2">
          Maintenance recommendation
        </h3>

        <p className="text-sm text-slate-300 leading-relaxed bg-slate-800/70 p-4 rounded-xl">
          {bearing.recommendation ||
            "Review the vibration behaviour of this bearing."}
        </p>
      </div>

      <div className="mt-5 text-xs text-slate-500 space-y-2">
        <p>
          Last normal reading:{" "}
          {bearing.last_normal_timestamp
            ? new Date(
                bearing.last_normal_timestamp
              ).toLocaleString()
            : "No normal reading recorded"}
        </p>

        <p>
          Last updated:{" "}
          {bearing.last_updated
            ? new Date(
                bearing.last_updated
              ).toLocaleString()
            : "—"}
        </p>

        <p>
          Alert thresholds are provisional:{" "}
          {bearing.thresholds_are_provisional
            ? "Yes"
            : "No"}
        </p>
      </div>
    </div>
  );
}

// --------------------------------------------------
// ROLLING ANOMALY CALCULATION
// --------------------------------------------------

function buildSensorHistory(readings) {
  const sorted = [...readings].sort(
    (a, b) =>
      new Date(a.timestamp) - new Date(b.timestamp)
  );

  const result = [];

  let segment = [];
  let previousTime = null;

  for (const reading of sorted) {
    const currentTime = new Date(
      reading.timestamp
    ).getTime();

    if (!Number.isFinite(currentTime)) continue;

    if (
      previousTime !== null &&
      currentTime - previousTime > 30 * 60 * 1000
    ) {
      segment = [];
    }

    segment.push(reading);

    const recent = segment.slice(-50);

    const rollingRate =
      recent.length === 50
        ? (recent.filter(
            (item) =>
              item.is_anomaly === true ||
              item.is_anomaly === 1 ||
              item.is_anomaly === "true"
          ).length /
            50) *
          100
        : null;

    result.push({
      timestamp: reading.timestamp,
      anomalyScore: Number(reading.anomaly_score),
      isAnomaly:
        reading.is_anomaly === true ||
        reading.is_anomaly === 1 ||
        reading.is_anomaly === "true",
      rollingRate,
    });

    previousTime = currentTime;
  }

  return result;
}

// --------------------------------------------------
// HISTORICAL ANOMALY TREND
// --------------------------------------------------

function AnomalyTrend({ readings, bearingId }) {
  const bearingReadings = useMemo(
    () =>
      readings.filter(
        (reading) =>
          reading.bearing_id === bearingId
      ),
    [readings, bearingId]
  );

  const sensorIds = useMemo(
    () =>
      [
        ...new Set(
          bearingReadings.map(
            (reading) => reading.sensor_id
          )
        ),
      ].sort(),
    [bearingReadings]
  );

  if (!bearingReadings.length) {
    return (
      <div className="panel p-5 mt-6">
        <h3 className="font-semibold text-lg">
          Historical anomaly trend
        </h3>

        <p className="text-sm text-slate-400 mt-3">
          No historical readings available for this bearing.
          Check whether the backend returns individual readings.
        </p>
      </div>
    );
  }

  return (
    <div className="panel p-5 mt-6">
      <div className="flex flex-wrap justify-between items-center gap-3">
        <div>
          <h3 className="font-semibold text-lg">
            Historical anomaly trend
          </h3>

          <p className="text-xs text-slate-400 mt-1">
            Sensor-wise vibration anomaly behaviour
          </p>
        </div>

        <span className="text-xs text-slate-500">
          {bearingReadings.length} readings
        </span>
      </div>

      <div className="mt-5 space-y-8">
        {sensorIds.map((sensorId) => {
          const history = buildSensorHistory(
            bearingReadings.filter(
              (reading) =>
                reading.sensor_id === sensorId
            )
          );

          const completePoints = history.filter(
            (point) =>
              point.rollingRate !== null
          ).length;

          return (
            <div key={sensorId}>
              <div className="flex justify-between items-center mb-3">
                <h4 className="text-sm font-semibold">
                  {sensorId}
                </h4>

                <span className="text-xs text-slate-500">
                  {completePoints} complete trend points
                </span>
              </div>

              <div className="w-full h-64">
                <ResponsiveContainer
                  width="100%"
                  height="100%"
                >
                  <LineChart
                    data={history}
                    margin={{
                      top: 10,
                      right: 15,
                      left: 0,
                      bottom: 5,
                    }}
                  >
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="#334155"
                    />

                    <XAxis
                      dataKey="timestamp"
                      tickFormatter={(value) =>
                        new Date(value).toLocaleDateString(
                          undefined,
                          {
                            day: "2-digit",
                            month: "short",
                          }
                        ) +
                        " " +
                        new Date(value).toLocaleTimeString(
                          undefined,
                          {
                            hour: "2-digit",
                            minute: "2-digit",
                          }
                        )
                      }
                      stroke="#94a3b8"
                      tick={{ fontSize: 10 }}
                      minTickGap={40}
                    />

                    <YAxis
                      domain={[0, 100]}
                      stroke="#94a3b8"
                      tick={{ fontSize: 11 }}
                      unit="%"
                    />

                    <Tooltip
                      labelFormatter={(value) =>
                        new Date(value).toLocaleString()
                      }
                      formatter={(value, name) => [
                        value === null ||
                        value === undefined
                          ? "Insufficient history"
                          : `${Number(value).toFixed(2)}%`,
                        name,
                      ]}
                      contentStyle={{
                        background: "#0f172a",
                        border: "1px solid #334155",
                        borderRadius: "10px",
                        color: "#fff",
                      }}
                    />

                    <Legend />

                    <ReferenceLine
                      y={30}
                      stroke="#fbbf24"
                      strokeDasharray="5 5"
                      label={{
                        value: "Warning 30%",
                        fill: "#fbbf24",
                        fontSize: 10,
                      }}
                    />

                    <ReferenceLine
                      y={60}
                      stroke="#f87171"
                      strokeDasharray="5 5"
                      label={{
                        value: "Critical 60%",
                        fill: "#f87171",
                        fontSize: 10,
                      }}
                    />

                    <Line
                      type="monotone"
                      dataKey="rollingRate"
                      name="Rolling anomaly rate"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={false}
                      connectNulls={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <p className="text-xs text-slate-500 mt-2">
                Rolling rate uses 50 consecutive readings.
                Windows reset after gaps exceeding 30 minutes.
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// --------------------------------------------------
// MAINTENANCE ALERTS
// --------------------------------------------------

function MaintenanceAlerts({
  assessments,
  onSelectBearing,
}) {
  const alerts = assessments
    .filter(
      (bearing) =>
        bearing.status === "Warning" ||
        bearing.status === "Critical"
    )
    .sort((a, b) => {
      const priority = {
        Critical: 0,
        Warning: 1,
      };

      return priority[a.status] - priority[b.status];
    });

  const criticalCount = alerts.filter(
    (bearing) => bearing.status === "Critical"
  ).length;

  const warningCount = alerts.filter(
    (bearing) => bearing.status === "Warning"
  ).length;

  return (
    <section className="panel p-6">
      <div className="flex flex-wrap justify-between items-center gap-3 mb-5">
        <div>
          <h2 className="text-xl font-bold">
            Maintenance Alerts
          </h2>

          <p className="text-sm text-slate-400 mt-1">
            Bearings requiring attention
          </p>
        </div>

        <div className="flex gap-2">
          <span className="px-3 py-1 rounded-full text-xs font-semibold bg-red-500/15 text-red-400">
            {criticalCount} Critical
          </span>

          <span className="px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-400">
            {warningCount} Warning
          </span>
        </div>
      </div>

      {alerts.length === 0 ? (
        <div className="rounded-xl bg-slate-800/60 border border-slate-700 p-6 text-center">
          <div className="text-emerald-400 text-2xl mb-2">
            ✓
          </div>

          <p className="font-semibold">
            No active maintenance alerts
          </p>

          <p className="text-sm text-slate-400 mt-1">
            No bearings currently meet the provisional
            warning or critical conditions.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {alerts.map((bearing) => (
            <button
              key={bearing.bearing_id}
              onClick={() => onSelectBearing(bearing)}
              className={`w-full text-left rounded-xl border p-4 transition hover:bg-slate-800/80 ${
                bearing.status === "Critical"
                  ? "border-red-500/40 bg-red-500/5"
                  : "border-amber-500/40 bg-amber-500/5"
              }`}
            >
              <div className="flex flex-wrap justify-between items-center gap-3">
                <div className="flex items-center gap-3">
                  <span
                    className={`w-2.5 h-2.5 rounded-full ${
                      bearing.status === "Critical"
                        ? "bg-red-400"
                        : "bg-amber-400"
                    }`}
                  />

                  <div>
                    <p className="font-semibold">
                      Bearing {bearing.bearing_id}
                    </p>

                    <p className="text-xs text-slate-400 mt-1">
                      {bearing.status === "Critical"
                        ? "Sustained critical vibration anomaly"
                        : "Abnormal vibration behaviour detected"}
                    </p>
                  </div>
                </div>

                <StatusBadge status={bearing.status} />
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-4">
                <div>
                  <p className="text-xs text-slate-500">
                    Mean anomaly rate
                  </p>

                  <p className="font-semibold mt-1">
                    {bearing.mean_rolling_anomaly_rate ?? "—"}%
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-500">
                    Maximum anomaly rate
                  </p>

                  <p className="font-semibold mt-1">
                    {bearing.max_rolling_anomaly_rate ?? "—"}%
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-500">
                    Consecutive anomalies
                  </p>

                  <p className="font-semibold mt-1">
                    {bearing.max_consecutive_anomalies ?? "—"}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-500">
                    Anomalous sensors
                  </p>

                  <p className="font-semibold mt-1">
                    {bearing.anomaly_sensor_count ?? 0}/
                    {bearing.available_sensor_count ?? 0}
                  </p>
                </div>
              </div>

              <div className="border-t border-slate-700/70 mt-4 pt-3">
                <p className="text-xs text-slate-400">
                  Last updated:{" "}
                  {bearing.last_updated
                    ? new Date(
                        bearing.last_updated
                      ).toLocaleString()
                    : "—"}
                </p>

                <p className="text-sm text-slate-300 mt-2">
                  {bearing.recommendation ||
                    "Review this bearing's vibration behaviour."}
                </p>

                <p className="text-xs text-cyan-400 mt-3">
                  Click to inspect bearing →
                </p>
              </div>
            </button>
          ))}
        </div>
      )}

      <p className="text-xs text-slate-500 mt-5">
        Alerts are based on provisional anomaly thresholds.
        An anomaly indicates unusual vibration behaviour,
        not confirmed physical damage.
      </p>
    </section>
  );
}

// --------------------------------------------------
// DASHBOARD SUMMARY
// --------------------------------------------------

function SummaryCards({
  assessments,
  resultInfo,
}) {
  const criticalCount = assessments.filter(
    (b) => b.status === "Critical"
  ).length;

  const warningCount = assessments.filter(
    (b) => b.status === "Warning"
  ).length;

  const healthyCount = assessments.filter(
    (b) => b.status === "Healthy"
  ).length;

  return (
    <section className="grid grid-cols-2 xl:grid-cols-4 gap-4 mb-7">
      <div className="panel p-5">
        <p className="text-sm text-slate-400">
          Virtual bearings
        </p>

        <p className="text-3xl font-bold mt-2">
          {resultInfo.totalBearings}
        </p>
      </div>

      <div className="panel p-5">
        <p className="text-sm text-slate-400">
          Sensor readings
        </p>

        <p className="text-3xl font-bold mt-2">
          {resultInfo.processedReadings}
        </p>
      </div>

      <div className="panel p-5">
        <p className="text-sm text-slate-400">
          Critical bearings
        </p>

        <p className="text-3xl font-bold text-red-400 mt-2">
          {criticalCount}
        </p>
      </div>

      <div className="panel p-5">
        <p className="text-sm text-slate-400">
          Warning bearings
        </p>

        <p className="text-3xl font-bold text-amber-400 mt-2">
          {warningCount}
        </p>
      </div>
    </section>
  );
}

// --------------------------------------------------
// SYSTEM OVERVIEW
// --------------------------------------------------

function SystemOverview({
  assessments,
  resultInfo,
  readings,
}) {
  const criticalCount = assessments.filter(
    (b) => b.status === "Critical"
  ).length;

  const warningCount = assessments.filter(
    (b) => b.status === "Warning"
  ).length;

  const healthyCount = assessments.filter(
    (b) => b.status === "Healthy"
  ).length;

  return (
    <div className="panel p-6">
      <h2 className="font-bold text-lg">
        System overview
      </h2>

      <div className="space-y-5 mt-6">
        <div className="flex justify-between">
          <span className="text-slate-400 text-sm">
            Healthy
          </span>

          <span className="text-emerald-400 font-bold">
            {healthyCount}
          </span>
        </div>

        <div className="flex justify-between">
          <span className="text-slate-400 text-sm">
            Warning
          </span>

          <span className="text-amber-400 font-bold">
            {warningCount}
          </span>
        </div>

        <div className="flex justify-between">
          <span className="text-slate-400 text-sm">
            Critical
          </span>

          <span className="text-red-400 font-bold">
            {criticalCount}
          </span>
        </div>

        <div className="h-px bg-slate-700" />

        <p className="text-xs text-slate-400 leading-relaxed">
          Conditions are calculated from vibration anomaly
          indicators and provisional rolling thresholds.
          An anomaly indicates unusual vibration behaviour,
          not confirmed physical damage.
        </p>

        <div className="h-px bg-slate-700" />

        <p className="text-xs text-slate-500">
          Total processed sensor readings:{" "}
          {resultInfo.processedReadings}
        </p>

        <p className="text-xs text-slate-500">
          Individual historical predictions:{" "}
          {readings.length}
        </p>
      </div>
    </div>
  );
}

// --------------------------------------------------
// MAIN APPLICATION
// --------------------------------------------------

export default function App() {
  const [dataset, setDataset] = useState("set3");

  const [maxRecordings, setMaxRecordings] =
    useState(60);

  const [assessments, setAssessments] =
    useState([]);

  const [readings, setReadings] = useState([]);

  const [selectedBearing, setSelectedBearing] =
    useState(null);

  const [activeTab, setActiveTab] =
    useState("dashboard");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const [resultInfo, setResultInfo] =
    useState(null);

  // --------------------------------------------------
  // PROCESS TELEMETRY
  // --------------------------------------------------

  async function processTelemetry() {
    const count = Number(maxRecordings);

    if (
      !Number.isInteger(count) ||
      count < 1 ||
      count > 5000
    ) {
      setError(
        "Enter a valid recording count between 1 and 5000."
      );
      return;
    }

    setLoading(true);
    setError("");

    setAssessments([]);
    setReadings([]);
    setSelectedBearing(null);
    setResultInfo(null);

    try {
      const response = await fetch(API_URL, {
        method: "POST",

        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },

        body: JSON.stringify({
          dataset,
          directory: DATASET_DIRECTORIES[dataset],
          max_recordings: count,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail
            ? typeof data.detail === "string"
              ? data.detail
              : JSON.stringify(data.detail)
            : "Unable to process telemetry."
        );
      }

      if (!data.success) {
        throw new Error(
          "Telemetry processing was unsuccessful."
        );
      }

      if (!Array.isArray(data.assessments)) {
        throw new Error(
          "The API returned an invalid assessments response."
        );
      }

      if (!Array.isArray(data.readings)) {
        throw new Error(
          "The API response does not contain historical readings. Check the backend route to return readings."
        );
      }

      setAssessments(data.assessments);
      setReadings(data.readings);

      setResultInfo({
        processedReadings: data.processed_readings,
        processedSensors: data.processed_sensors,
        totalBearings: data.total_bearings,
      });

      if (data.assessments.length > 0) {
        setSelectedBearing(data.assessments[0]);
      }

      setActiveTab("dashboard");
    } catch (err) {
      setError(
        err.message ||
          "Could not connect to the backend."
      );
    } finally {
      setLoading(false);
    }
  }

  // --------------------------------------------------
  // NAVIGATION
  // --------------------------------------------------

  const pageInfo = {
    dashboard: {
      title: "Dashboard Overview",
      description:
        "Overall bearing health and monitoring summary.",
    },

    monitoring: {
      title: "Bearing Monitoring",
      description:
        "Inspect individual virtual bearing units.",
    },

    anomaly: {
      title: "Anomaly Detection",
      description:
        "Explore sensor-wise vibration anomaly behaviour.",
    },

    alerts: {
      title: "Maintenance Alerts",
      description:
        "Review bearings requiring maintenance attention.",
    },
  };

  // --------------------------------------------------
  // SHARED BEARING SELECTOR
  // --------------------------------------------------

  function selectBearing(bearing) {
    setSelectedBearing(bearing);
  }

  // --------------------------------------------------
  // RENDER
  // --------------------------------------------------

  return (
    <div className="min-h-screen bg-[#080f1e] text-white">

      {/* SIDEBAR */}

      <aside className="hidden lg:flex fixed left-0 top-0 h-screen w-64 border-r border-slate-800 bg-[#0b1425] flex-col p-6 z-20">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-cyan-400 text-slate-950 flex items-center justify-center font-black">
            F
          </div>

          <div>
            <h1 className="font-bold text-lg">
              ForgeTwin
            </h1>

            <p className="text-xs text-slate-500">
              Bearing Intelligence
            </p>
          </div>
        </div>

        <nav className="mt-12 space-y-3">
          {navigationTabs.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`w-full text-left px-4 py-3 rounded-xl text-sm transition flex items-center gap-3 ${
                activeTab === tab.id
                  ? "sidebar-active"
                  : "sidebar-item"
              }`}
            >
              <span>{tab.icon}</span>
              {tab.label}

              {tab.id === "alerts" &&
                assessments.filter(
                  (b) =>
                    b.status === "Warning" ||
                    b.status === "Critical"
                ).length > 0 && (
                  <span className="ml-auto text-xs bg-red-500/20 text-red-400 rounded-full px-2 py-1">
                    {
                      assessments.filter(
                        (b) =>
                          b.status === "Warning" ||
                          b.status === "Critical"
                      ).length
                    }
                  </span>
                )}
            </button>
          ))}
        </nav>

        <div className="mt-auto text-xs text-slate-500">
          <p>NASA IMS Research Dataset</p>

          <p className="mt-1">
            Historical telemetry mode
          </p>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="lg:ml-64 p-5 md:p-8 max-w-[1600px]">

        {/* HEADER */}

        <header className="flex flex-wrap justify-between items-center gap-4 mb-8">
          <div>
            <p className="text-sm text-cyan-400 font-medium">
              INDUSTRIAL DIGITAL TWIN
            </p>

            <h1 className="text-3xl font-bold mt-2">
              Bearing Monitoring Dashboard
            </h1>

            <p className="text-slate-400 mt-2 text-sm">
              Monitor virtual bearing conditions using
              historical vibration telemetry.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className="w-2 h-2 bg-emerald-400 rounded-full" />
            Backend endpoint configured
          </div>
        </header>

        {/* MOBILE NAVIGATION */}

        <div className="lg:hidden mb-6 overflow-x-auto">
          <div className="flex gap-2 min-w-max">
            {navigationTabs.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-4 py-3 rounded-xl text-sm ${
                  activeTab === tab.id
                    ? "sidebar-active"
                    : "sidebar-item"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* PAGE HEADING */}

        <div className="mb-6">
          <h2 className="text-2xl font-bold">
            {pageInfo[activeTab].title}
          </h2>

          <p className="text-sm text-slate-400 mt-1">
            {pageInfo[activeTab].description}
          </p>
        </div>

        {/* CONTROLS */}

        <section className="panel p-5 mb-7">
          <div className="flex flex-wrap gap-5 items-end">

            <div>
              <label className="block text-xs text-slate-400 mb-2">
                Dataset
              </label>

              <select
                value={dataset}
                onChange={(event) =>
                  setDataset(event.target.value)
                }
                className="control"
                disabled={loading}
              >
                {Object.entries(datasets).map(
                  ([key, label]) => (
                    <option key={key} value={key}>
                      {label}
                    </option>
                  )
                )}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">
                Number of recordings
              </label>

              <input
                type="number"
                min="1"
                max="5000"
                value={maxRecordings}
                onChange={(event) =>
                  setMaxRecordings(event.target.value)
                }
                className="control w-32"
                disabled={loading}
              />
            </div>

            <button
              onClick={processTelemetry}
              disabled={loading}
              className="bg-cyan-400 hover:bg-cyan-300 disabled:opacity-50 text-slate-950 font-bold px-6 py-3 rounded-xl transition"
            >
              {loading
                ? "Processing..."
                : "Process telemetry"}
            </button>
          </div>

          <p className="text-xs text-slate-500 mt-4">
            Processes historical NASA IMS recordings
            from the selected dataset.
          </p>
        </section>

        {/* ERROR */}

        {error && (
          <div className="bg-red-500/10 border border-red-500/30 text-red-300 rounded-xl p-4 mb-6 text-sm">
            {error}
          </div>
        )}

        {/* EMPTY STATE */}

        {!resultInfo && !loading && !error && (
          <div className="panel p-12 text-center">
            <div className="text-4xl mb-4">
              ◉
            </div>

            <h2 className="text-xl font-semibold">
              No telemetry loaded
            </h2>

            <p className="text-slate-400 text-sm mt-2">
              Select a dataset and process its recordings
              to view bearing conditions.
            </p>
          </div>
        )}

        {/* LOADING STATE */}

        {loading && (
          <div className="panel p-12 text-center">
            <div className="text-cyan-400 text-3xl mb-3">
              ◌
            </div>

            <p className="font-semibold">
              Processing historical telemetry...
            </p>

            <p className="text-sm text-slate-400 mt-2">
              Extracting vibration features and assessing
              bearing conditions.
            </p>
          </div>
        )}

        {/* RESULTS */}

        {resultInfo && !loading && (
          <>
            {/* DASHBOARD TAB */}

            {activeTab === "dashboard" && (
              <>
                <SummaryCards
                  assessments={assessments}
                  resultInfo={resultInfo}
                />

                <section className="mb-8">
                  <div className="flex justify-between items-center mb-4">
                    <h2 className="text-xl font-bold">
                      Virtual Bearing Units
                    </h2>

                    <span className="text-xs text-slate-500">
                      {datasets[dataset]}
                    </span>
                  </div>

                  <div className="grid sm:grid-cols-2 xl:grid-cols-4 gap-4">
                    {assessments.map((bearing) => (
                      <BearingCard
                        key={bearing.bearing_id}
                        bearing={bearing}
                        selected={
                          selectedBearing?.bearing_id ===
                          bearing.bearing_id
                        }
                        onClick={() =>
                          selectBearing(bearing)
                        }
                      />
                    ))}
                  </div>
                </section>

                <section className="grid xl:grid-cols-3 gap-5">
                  <div className="xl:col-span-2">
                    <BearingDetails
                      bearing={selectedBearing}
                    />
                  </div>

                  <SystemOverview
                    assessments={assessments}
                    resultInfo={resultInfo}
                    readings={readings}
                  />
                </section>
              </>
            )}

            {/* BEARING MONITORING TAB */}

            {activeTab === "monitoring" && (
              <section className="grid xl:grid-cols-3 gap-5">
                <div className="xl:col-span-2">
                  <div className="panel p-5 mb-5">
                    <h3 className="font-bold text-lg mb-4">
                      Select virtual bearing
                    </h3>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      {assessments.map((bearing) => (
                        <button
                          key={bearing.bearing_id}
                          onClick={() =>
                            selectBearing(bearing)
                          }
                          className={`rounded-xl border p-3 text-left ${
                            selectedBearing?.bearing_id ===
                            bearing.bearing_id
                              ? "border-cyan-400 bg-cyan-400/10"
                              : "border-slate-700 bg-slate-800/60"
                          }`}
                        >
                          <p className="font-semibold">
                            {bearing.bearing_id}
                          </p>

                          <div className="mt-2">
                            <StatusBadge
                              status={bearing.status}
                            />
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  <BearingDetails
                    bearing={selectedBearing}
                  />

                  {selectedBearing && (
                    <AnomalyTrend
                      readings={readings}
                      bearingId={
                        selectedBearing.bearing_id
                      }
                    />
                  )}
                </div>

                <SystemOverview
                  assessments={assessments}
                  resultInfo={resultInfo}
                  readings={readings}
                />
              </section>
            )}

            {/* ANOMALY DETECTION TAB */}

            {activeTab === "anomaly" && (
              <section>
                <div className="panel p-5 mb-5">
                  <h3 className="font-bold text-lg">
                    Sensor Anomaly Analysis
                  </h3>

                  <p className="text-sm text-slate-400 mt-2">
                    Examine rolling anomaly behaviour for
                    the selected bearing's sensors.
                  </p>

                  <label className="block text-xs text-slate-400 mt-5 mb-2">
                    Select bearing
                  </label>

                  <select
                    className="control"
                    value={
                      selectedBearing?.bearing_id || ""
                    }
                    onChange={(event) => {
                      const bearing = assessments.find(
                        (item) =>
                          item.bearing_id ===
                          event.target.value
                      );

                      selectBearing(bearing || null);
                    }}
                  >
                    {assessments.map((bearing) => (
                      <option
                        key={bearing.bearing_id}
                        value={bearing.bearing_id}
                      >
                        {bearing.bearing_id}
                      </option>
                    ))}
                  </select>
                </div>

                {selectedBearing && (
                  <>
                    <div className="panel p-5 mb-5">
                      <div className="flex justify-between items-center">
                        <div>
                          <p className="text-sm text-slate-400">
                            Selected bearing
                          </p>

                          <h3 className="text-2xl font-bold mt-1">
                            {selectedBearing.bearing_id}
                          </h3>
                        </div>

                        <StatusBadge
                          status={selectedBearing.status}
                        />
                      </div>

                      <div className="grid grid-cols-2 md:grid-cols-3 gap-3 mt-5">
                        <Metric
                          label="Mean anomaly rate"
                          value={
                            selectedBearing.mean_rolling_anomaly_rate
                          }
                          suffix="%"
                        />

                        <Metric
                          label="Maximum anomaly rate"
                          value={
                            selectedBearing.max_rolling_anomaly_rate
                          }
                          suffix="%"
                        />

                        <Metric
                          label="Consecutive anomalies"
                          value={
                            selectedBearing.max_consecutive_anomalies
                          }
                        />
                      </div>
                    </div>

                    <AnomalyTrend
                      readings={readings}
                      bearingId={
                        selectedBearing.bearing_id
                      }
                    />
                  </>
                )}
              </section>
            )}

            {/* MAINTENANCE ALERTS TAB */}

            {activeTab === "alerts" && (
              <MaintenanceAlerts
                assessments={assessments}
                onSelectBearing={(bearing) => {
                  selectBearing(bearing);
                  setActiveTab("monitoring");
                }}
              />
            )}
          </>
        )}

        {/* FOOTER */}

        <footer className="mt-10 border-t border-slate-800 pt-5 text-xs text-slate-500 flex flex-wrap justify-between gap-3">
          <span>
            ForgeTwin · Bearing Condition Monitoring
          </span>

          <span>
            NASA IMS historical dataset · Research prototype
          </span>
        </footer>
      </main>
    </div>
  );
}
