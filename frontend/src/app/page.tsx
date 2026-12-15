import { Dashboard } from "@/components/Dashboard";

export default function HomePage() {
  return (
    <main>
      <section className="hero-copy">
        <p>
          Score one student with the Phase 7 FastAPI champion. Results show
          at-risk class, probability, threshold, and live model meta from{" "}
          <code>/health</code>.
        </p>
      </section>
      <Dashboard />
    </main>
  );
}
