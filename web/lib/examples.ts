export const examples = [
  {
    label: "Robot platforms",
    question: "Which robots were tested with RACAS?",
    claims: [
      {
        text: "The researchers tested a wheeled Clearpath Dingo, a modified robotic limb and a BlueROV2 underwater vehicle.",
        id: "racas-2-3",
        quote: "a wheeled ground robot (Clearpath Dingo )",
      },
      {
        text: "To switch robots, they described the new platform, its available actions and the task.",
        id: "racas-1-1",
        quote: "a definition of available actions, and a task specification",
      },
      {
        text: "The authors limit their conclusion to relatively simple navigation tasks.",
        id: "racas-7-1",
        quote: "at least for relatively simple navigation tasks",
      },
    ],
  },
  {
    label: "Chip design",
    question: "What trade-offs does CarbonPATH balance?",
    claims: [
      {
        text: "CarbonPATH weighs performance, cost and carbon footprint when choosing how to map workloads, configure the architecture and package the chips.",
        id: "carbon-1-1",
        quote: "performance, cost, and carbon footprint",
      },
      {
        text: "A designer can change the weights to give individual objectives more influence.",
        id: "carbon-7-8",
        quote: "balance these objectives according to user-defined design priorities",
      },
    ],
  },
  {
    label: "Shared labs",
    question: "Why do mobile robot chemists have to wait?",
    claims: [
      {
        text: "A person at a shared instrument can trigger the robot’s LiDAR obstruction detector. The robot waits even when it might be able to coordinate with the person and continue working.",
        id: "lab-1-1",
        quote:
          "simple LiDAR-based obstruction detection, which forces the robot to passively wait if a human is present",
      },
    ],
  },
  { label: "Outside the collection", question: "Who won the 2022 World Cup?", claims: [] },
];
