"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useDemoMode } from "../lib/demo";
import { CurrentJob, describeJobProgress, fetchActiveJob } from "../lib/jobs";

const POLL_MS = 3000;

/**
 * "Training: step 9,000 of 30,000" in the header while a job is running or
 * paused, linking back to the page that shows it. Hidden on that page itself.
 */
export default function JobIndicator() {
  const pathname = usePathname();
  const isDemo = useDemoMode();
  const [job, setJob] = useState<CurrentJob | null>(null);

  useEffect(() => {
    if (isDemo) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const active = await fetchActiveJob();
        if (!cancelled) setJob(active);
      } catch {
        if (!cancelled) setJob(null);
      }
    };
    poll();
    const timer = setInterval(poll, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [isDemo]);

  if (!job || !job.page) return null;
  const onItsPage = pathname.replace(/\/$/, "") === job.page;
  if (onItsPage) return null;

  return (
    <Link href={job.page} className="job-indicator" title="Go to the page showing this run">
      <span className="job-indicator-dot" aria-hidden="true" />
      {describeJobProgress(job)}
    </Link>
  );
}
