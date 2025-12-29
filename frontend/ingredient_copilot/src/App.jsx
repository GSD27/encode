import { useState, useRef } from "react";
import { analyzeImage } from "./api";
import Chat from "./Chat";

export default function App() {
  const [file, setFile] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [error, setError] = useState("");
  const fileInputRef = useRef(null);

  const steps = [
    "Thinking about your health...",
    "Interpreting the label...",
    "Reasoning through the trade-offs...",
    "Finalizing advice for you..."
  ];

  async function startCoPilot(incomingFile) {
    const fileToProcess = incomingFile || file;
    if (!fileToProcess) return;

    setLoading(true);
    setError("");
    setStep(0);

    const timer = setInterval(() => {
      setStep(prev => (prev < 3 ? prev + 1 : prev));
    }, 2000);

    try {
      const data = await analyzeImage(fileToProcess);
      clearInterval(timer);

      if (data.error) {
        setError(data.error);
      } else {
        setHistory(data.history || []);
        setFile(null);
      }
    } catch (err) {
      clearInterval(timer);
      setError(err.message || "My reasoning engine is temporarily offline.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-main ai-native">
      <div className="dashboard-container">
        <header className="fade-in">
          <div className="ai-badge">AI CO-PILOT ACTIVE</div>
          <h1>How can I help you eat better today?</h1>
          <p className="subtitle">Scan any label. I'll handle the complex part.</p>
        </header>

        <section className="co-pilot-input card fade-in">
          <div
            className={`drop-zone ${file ? 'has-file' : ''}`}
            onClick={() => fileInputRef.current.click()}
          >
            <input
              type="file"
              accept="image/*"
              onChange={(e) => {
                const selectedFile = e.target.files[0];
                if (selectedFile) {
                  setFile(selectedFile);
                  startCoPilot(selectedFile);
                  e.target.value = ''; // Reset so the same file can be scanned again
                }
              }}
              ref={fileInputRef}
              style={{ display: 'none' }}
            />
            {loading ? (
              <div className="thinking-state">
                <div className="loader large"></div>
                <p>{steps[step]}</p>
              </div>
            ) : file ? (
              <p className="file-name">Processing {file.name}...</p>
            ) : (
              <div className="prompt-text">
                <span className="icon">📷</span>
                <p>Drop a label image or <strong>click to scan</strong></p>
              </div>
            )}
          </div>

          {error && <div className="error-pill">{error}</div>}
        </section>

        <section className="co-pilot-chat">
          {history.length > 0 ? (
            <Chat history={history} />
          ) : !loading && (
            <div className="empty-state">
              <div className="suggestion-grid">
                <div className="suggestion" onClick={() => fileInputRef.current.click()}>
                  "Is this safe for my kids?"
                </div>
                <div className="suggestion" onClick={() => fileInputRef.current.click()}>
                  "Will this spike my sugar?"
                </div>
              </div>
            </div>
          )}
        </section>
      </div>

      <footer className="fade-in">
        AI-Native Intelligent Ingredient Co-Pilot • Reasoning under uncertainty
      </footer>
    </main>
  );
}
