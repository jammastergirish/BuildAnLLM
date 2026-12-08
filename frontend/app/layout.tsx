import "katex/dist/katex.min.css";
import "./globals.css";
import type { ReactNode } from "react";
import { IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import DemoBanner from "../components/DemoBanner";
import JobIndicator from "../components/JobIndicator";
import Nav from "../components/Nav";
import PlausibleAnalytics from "../components/PlausibleAnalytics";

const plexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata = {
  title: "Build an LLM",
  description: "From equations to execution",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${plexSans.variable} ${plexMono.variable}`}>
      <body>
        <PlausibleAnalytics />
        <header className="site-header">
          <div className="header-left">
            <div className="brand">
              Build an LLM
              <span>From equations to execution</span>
            </div>
            <JobIndicator />
          </div>
          <DemoBanner />
          <Nav />
        </header>
        <main>{children}</main>
        <footer className="site-footer">
          Created by{" "}
          <a
            href="https://www.girish.xyz"
            target="_blank"
            rel="noopener noreferrer"
          >
            Girish Gupta
          </a>
        </footer>
      </body>
    </html>
  );
}
