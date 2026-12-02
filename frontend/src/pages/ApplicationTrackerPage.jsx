import { useState, useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import Layout from "../components/Layout";

export default function ApplicationTrackerPage() {
  const navigate = useNavigate();
  const [applications, setApplications] = useState([]);
  const [filterStatus, setFilterStatus] = useState("ALL");
  const [searchQuery, setSearchQuery] = useState("");

  const loadApplications = () => {
    try {
      const stored = localStorage.getItem("career_companion_applications");
      if (stored) {
        setApplications(JSON.parse(stored));
      } else {
        const defaultApp = [
          {
            id: 1,
            key: "openai labs_backend developer intern",
            company: "OpenAI Labs",
            title: "Backend Developer Intern",
            location: "Hyderabad (Hybrid)",
            stipend: "₹35,000 / month",
            applied_date: "Nov 25, 2026",
            status: "Under Review",
            note: "Submitted with customized ATS resume and FastAPI microservice portfolio.",
            portfolioLink: "https://github.com/alexstudent-dev"
          }
        ];
        setApplications(defaultApp);
        localStorage.setItem("career_companion_applications", JSON.stringify(defaultApp));
      }
    } catch (err) {
      console.warn("Could not load applications:", err);
      setApplications([]);
    }
  };

  useEffect(() => {
    loadApplications();
  }, []);

  const handleStatusChange = (appKey, newStatus) => {
    const updated = applications.map((a) =>
      a.key === appKey ? { ...a, status: newStatus } : a
    );
    setApplications(updated);
    try {
      localStorage.setItem("career_companion_applications", JSON.stringify(updated));
    } catch (err) {
      console.warn("Storage error:", err);
    }
  };

  const handleRemove = (appKey) => {
    const updated = applications.filter((a) => a.key !== appKey);
    setApplications(updated);
    try {
      localStorage.setItem("career_companion_applications", JSON.stringify(updated));
      const storedKeys = localStorage.getItem("applied_internship_keys");
      if (storedKeys) {
        const keysArr = JSON.parse(storedKeys).filter((k) => k !== appKey);
        localStorage.setItem("applied_internship_keys", JSON.stringify(keysArr));
      }
    } catch (err) {
      console.warn("Storage error:", err);
    }
  };

  const filteredApps = applications.filter((app) => {
    const matchesStatus = filterStatus === "ALL" || app.status === filterStatus;
    const matchesSearch =
      app.company.toLowerCase().includes(searchQuery.toLowerCase()) ||
      app.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (app.location && app.location.toLowerCase().includes(searchQuery.toLowerCase()));
    return matchesStatus && matchesSearch;
  });

  const totalSubmitted = applications.length;
  const inReviewCount = applications.filter((a) => a.status === "Under Review").length;
  const interviewCount = applications.filter((a) => a.status === "Interview Scheduled").length;

  return (
    <Layout
      title="Application Tracker"
      subtitle="Track your submitted internship applications, application status, and interview preparation"
    >
      <div className="tracker-page-container">
        {/* KPI Summary Cards */}
        <div className="tracker-stats-grid">
          <div className="tracker-kpi-card">
            <div className="tracker-kpi-icon" style={{ backgroundColor: "#FEF2F2", color: "#DC2626" }}>
              📋
            </div>
            <div className="tracker-kpi-content">
              <span className="tracker-kpi-label">Total Applied</span>
              <h3 className="tracker-kpi-val">{totalSubmitted}</h3>
              <small>Across active tech roles</small>
            </div>
          </div>

          <div className="tracker-kpi-card">
            <div className="tracker-kpi-icon" style={{ backgroundColor: "#FFFBEB", color: "#D97706" }}>
              ⏳
            </div>
            <div className="tracker-kpi-content">
              <span className="tracker-kpi-label">Under Review</span>
              <h3 className="tracker-kpi-val">{inReviewCount}</h3>
              <small>Recruiter screening</small>
            </div>
          </div>

          <div className="tracker-kpi-card">
            <div className="tracker-kpi-icon" style={{ backgroundColor: "#ECFDF5", color: "#059669" }}>
              🎤
            </div>
            <div className="tracker-kpi-content">
              <span className="tracker-kpi-label">Interview Stage</span>
              <h3 className="tracker-kpi-val">{interviewCount}</h3>
              <small>Ready for mock prep</small>
            </div>
          </div>

          <div className="tracker-kpi-card">
            <div className="tracker-kpi-icon" style={{ backgroundColor: "#EFF6FF", color: "#2563eb" }}>
              ⚡
            </div>
            <div className="tracker-kpi-content">
              <span className="tracker-kpi-label">Quick Action</span>
              <Link to="/job-matching" className="tracker-kpi-link">
                + Browse More Roles →
              </Link>
              <small>Match with your resume</small>
            </div>
          </div>
        </div>

        {/* Controls & Filter Bar */}
        <div className="tracker-controls-bar">
          <div className="tracker-search-box">
            <span className="tracker-search-icon">🔍</span>
            <input
              type="text"
              placeholder="Search by company, role, or location..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="tracker-search-input"
            />
          </div>

          <div className="tracker-filter-pills">
            {["ALL", "Submitted", "Under Review", "Interview Scheduled", "Offer Received"].map((st) => (
              <button
                key={st}
                type="button"
                className={`tracker-pill-btn ${filterStatus === st ? "active" : ""}`}
                onClick={() => setFilterStatus(st)}
              >
                {st === "ALL" ? "All Applications" : st}
              </button>
            ))}
          </div>
        </div>

        {/* Applications List */}
        {filteredApps.length === 0 ? (
          <div className="tracker-empty-card">
            <div className="tracker-empty-icon">📭</div>
            <h4>No applications found</h4>
            <p>
              {searchQuery || filterStatus !== "ALL"
                ? "No applications matched your filter criteria. Try resetting your search or filter."
                : "You haven't submitted any internship applications yet. Explore matched tech internships and apply with 1 click!"}
            </p>
            <div className="tracker-empty-actions">
              <Link to="/job-matching" className="btn-primary">
                🎯 View Matched Internships (Module 4)
              </Link>
              <Link to="/knowledge-base" className="btn-secondary">
                🔍 Explore Knowledge Base (Module 3)
              </Link>
            </div>
          </div>
        ) : (
          <div className="tracker-cards-list">
            {filteredApps.map((app) => (
              <div key={app.key || app.id} className="tracker-item-card">
                <div className="tracker-item-header">
                  <div className="tracker-item-brand">
                    <div className="tracker-company-avatar">
                      {(app.company || "TC").slice(0, 2).toUpperCase()}
                    </div>
                    <div>
                      <h4 className="tracker-item-title">{app.title}</h4>
                      <div className="tracker-item-meta">
                        <strong>{app.company}</strong> • 📍 {app.location} • 💰 {app.stipend}
                      </div>
                    </div>
                  </div>

                  <div className="tracker-status-box">
                    <span className="tracker-date-tag">Applied: {app.applied_date}</span>
                    <select
                      className="tracker-status-select"
                      value={app.status}
                      onChange={(e) => handleStatusChange(app.key, e.target.value)}
                    >
                      <option value="Submitted">Submitted</option>
                      <option value="Under Review">Under Review</option>
                      <option value="Interview Scheduled">Interview Scheduled</option>
                      <option value="Offer Received">Offer Received</option>
                      <option value="Archived">Archived</option>
                    </select>
                  </div>
                </div>

                {app.note && (
                  <div className="tracker-note-snippet">
                    <strong>Applicant Note:</strong> {app.note}
                  </div>
                )}

                <div className="tracker-item-footer">
                  <div className="tracker-footer-links">
                    <Link
                      to={`/interview-prep?role=${encodeURIComponent(app.title)}`}
                      className="btn-tracker-prep"
                    >
                      🎤 Prepare Interview for {app.title}
                    </Link>
                    <Link
                      to={`/customizer?company=${encodeURIComponent(app.company)}&role=${encodeURIComponent(app.title)}`}
                      className="btn-tracker-tailor"
                    >
                      📄 Customize Resume & Cover Letter
                    </Link>
                  </div>

                  <button
                    type="button"
                    className="btn-tracker-remove"
                    onClick={() => handleRemove(app.key)}
                    title="Remove from tracking"
                  >
                    Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </Layout>
  );
}
