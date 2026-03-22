# Decision: Defer LangChain Integration for Core Orchestrator

**Short Summary**  
We will stick exclusively to LangGraph and custom tools for the immediate milestone to preserve clean observability for our self-healing loop. We are deferring LangChain integration until we can investigate a wrapper strategy to prevent trace pollution.

**Key Reasons**  
* **Trace Clarity:** LangChain's heavy abstractions and deeply nested call stacks pollute Weave traces. This breaks our core automated root-cause analysis (RCA) and self-healing logic, which relies on isolating specific failure nodes.
* **State Management:** LangGraph provides the precise control flow needed for our multi-agent system. Introducing LangChain risks swallowing delegation errors between Orchestrator, Research, and Reasoning agents.
* **Core Value Protection:** Retrace-AI's defining feature is its automated self-healing loop. Ensuring this logic works flawlessly takes precedence over saving development time with pre-built tools.

**Risks**  
* **Market Adoption:** Ignoring the massive LangChain ecosystem entirely could limit our total addressable market and result in a technically perfect product with few users.
* **Developer Velocity:** Building custom tools (e.g., calculators, API wrappers) requires more upfront engineering time compared to using out-of-the-box LangChain utilities.

**Next Steps**  
* Write the minimal custom tools (`calculator`, `mock_weather`) required to unblock the current LangGraph implementation and keep traces clean.
* Run an isolated technical spike using a single LangChain tool to see if wrapper calls can be collapsed or filtered out before feeding into the NetworkX RCA logic.
* Conduct user research to determine if target users primarily struggle to debug LangChain chains, LangGraph agents, or custom architectures to guide the long-term integration roadmap.