import { answer } from "@/lib/answer";
import { examples } from "@/lib/examples";
import Workspace from "./workspace";

export default async function Home() {
  const initial = await answer(
    { question: examples[0].question, mode: "example" },
    { getToken: async () => "" },
  );
  return <Workspace initial={{ ...initial, time: 0 }} />;
}
