import type { Mock } from "vitest";
import { render, screen } from "@testing-library/react";
import type { ReactNode } from "react";

import JobIndicator from "../../components/JobIndicator";
import { fetchJson } from "../../lib/api";
import { usePathname } from "next/navigation";

vi.mock("next/navigation", () => ({ usePathname: vi.fn() }));
vi.mock("next/link", () => ({
  default: ({ href, className, children }: { href: string; className?: string; children: ReactNode }) => (
    <a href={href} className={className}>
      {children}
    </a>
  ),
}));
vi.mock("../../lib/api", async () => {
  const actual = await vi.importActual<typeof import("../../lib/api")>("../../lib/api");
  return { ...actual, fetchJson: vi.fn() };
});

const fetchJsonMock = vi.mocked(fetchJson) as unknown as Mock<(path: string) => Promise<any>>;
const pathnameMock = usePathname as unknown as ReturnType<typeof vi.fn>;

const activeJob = {
  job_id: "j",
  kind: "pretrain",
  status: "running",
  iter: 9000,
  max_iters: 30000,
  created_at: 0,
  active: true,
  page: "/pretrain",
};

describe("JobIndicator", () => {
  beforeEach(() => {
    fetchJsonMock.mockReset();
  });

  it("shows the active job on other pages, linking to its page", async () => {
    pathnameMock.mockReturnValue("/inference");
    fetchJsonMock.mockResolvedValue({ job: activeJob });
    render(<JobIndicator />);
    const link = await screen.findByText("Training: step 9,000 of 30,000");
    expect(link.closest("a")).toHaveAttribute("href", "/pretrain");
  });

  it("is hidden on the job's own page", async () => {
    pathnameMock.mockReturnValue("/pretrain/");
    fetchJsonMock.mockResolvedValue({ job: activeJob });
    render(<JobIndicator />);
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByText(/Training:/)).not.toBeInTheDocument();
  });

  it("shows nothing when no job is active", async () => {
    pathnameMock.mockReturnValue("/");
    fetchJsonMock.mockResolvedValue({ job: null });
    render(<JobIndicator />);
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByText(/Training:/)).not.toBeInTheDocument();
  });
});
