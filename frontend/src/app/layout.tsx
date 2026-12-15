import type { Metadata } from "next";
import { Figtree, Fraunces } from "next/font/google";

import { ApiStatus } from "@/components/ApiStatus";

import "./globals.css";

const fraunces = Fraunces({
  subsets: ["latin"],
  variable: "--font-fraunces",
  display: "swap",
});

const figtree = Figtree({
  subsets: ["latin"],
  variable: "--font-figtree",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Early Signal · Student Risk",
  description:
    "Educational dashboard for the student-risk FastAPI champion model (no grades at prediction time).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${fraunces.variable} ${figtree.variable}`}>
        <div className="shell">
          <header className="brand-bar">
            <h1 className="brand">
              Early <span>Signal</span>
            </h1>
            <ApiStatus />
          </header>
          {children}
        </div>
      </body>
    </html>
  );
}
