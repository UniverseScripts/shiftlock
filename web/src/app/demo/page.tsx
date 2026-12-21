import type { Metadata } from "next";
import { DemoApp } from "@/components/demo/DemoApp";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import recording from "@/data/recording.json";

export const metadata: Metadata = { title: "shiftlock · live demo" };

export default function DemoPage() {
  return (
    <main>
      <PlaceholderBanner show={(recording as { placeholder?: boolean }).placeholder} />
      <DemoApp />
    </main>
  );
}
