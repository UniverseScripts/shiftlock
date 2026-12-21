import type { Metadata } from "next";
import { DemoApp } from "@/components/demo/DemoApp";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { SiteHeader } from "@/components/Signage";
import recording from "@/data/recording.json";

export const metadata: Metadata = { title: "shiftlock · live demo" };

export default function DemoPage() {
    return (
        <>
            <SiteHeader current="demo" />
            <main id="main">
                <PlaceholderBanner show={(recording as { placeholder?: boolean }).placeholder} />
                <DemoApp />
            </main>
        </>
    );
}
