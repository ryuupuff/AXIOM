"use client";

import { ChevronRight, Grid2X2, LayoutGrid, Radio, ScanLine, Terminal } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { useHealth } from "@/components/health-provider";

const navigation = [
  { href: "/", label: "Overview", icon: LayoutGrid },
  { href: "/explorer", label: "Dataset Explorer", icon: Grid2X2 },
  { href: "/inspector", label: "Perception Inspector", icon: ScanLine },
  { href: "/system", label: "System status", icon: Radio },
];

function Navigation({ pathname }: { pathname: string }) {
  return (
    <nav className="workspace-nav" aria-label="Workspace">
      {navigation.map(({ href, label, icon: Icon }) => (
        <Link key={href} href={href} aria-current={pathname === href ? "page" : undefined}>
          <Icon size={17} aria-hidden="true" /> {label}
        </Link>
      ))}
    </nav>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const section = navigation.find(({ href }) => href === pathname)?.label ?? "Workspace";
  const { connection } = useHealth();
  const status = { checking: "Connecting", connected: "Engine online", disconnected: "Engine offline" };

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">Skip to content</a>
      <aside className="sidebar">
        <Link href="/" className="brand" aria-label="AXIOM overview">
          <span aria-hidden="true" className="brand-mark"><i /><i /><i /><i /><i /></span>
          <span>AXIOM</span>
        </Link>
        <Navigation pathname={pathname} />
        <div className="sidebar-footer"><Terminal size={15} aria-hidden="true" /> Local prototype</div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <ChevronRight size={14} aria-hidden="true" />
            <span>{section}</span>
          </div>
          <span className="connection-status" data-state={connection.state} role="status">
            <i aria-hidden="true" /> {status[connection.state]}
          </span>
        </header>
        <main id="main-content" tabIndex={-1} className="workspace-content">{children}</main>
      </div>
    </div>
  );
}
