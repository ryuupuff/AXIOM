import type { Metadata } from "next";
import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import type { ReactNode } from "react";

import { AppShell } from "@/components/app-shell";
import { HealthProvider } from "@/components/health-provider";

import "./globals.css";

export const metadata: Metadata = {
  title: { default: "AXIOM · Reasoning Observatory", template: "%s · AXIOM" },
  description: "A local research workspace for ARC-AGI.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <body>
        <HealthProvider>
          <AppShell>{children}</AppShell>
        </HealthProvider>
      </body>
    </html>
  );
}
