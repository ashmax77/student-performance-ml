export default function HomePage() {
  return (
    <main>
      <section className="hero-copy">
        <p>
          Portfolio UI for the student-risk champion model. Talks to FastAPI{" "}
          <code>/health</code> and <code>/predict</code> through Next.js proxies —
          no G1/G2/G3 at prediction time.
        </p>
      </section>
      <section className="panel">
        <h2>Workspace</h2>
        <p className="placeholder">
          Predict form and result view land in the next commits on this branch.
        </p>
      </section>
    </main>
  );
}
