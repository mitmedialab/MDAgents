# UML Class Diagram

Classes marked (planned) are built in later phases.

```mermaid
classDiagram
    class MedicalCase {
        <<immutable>>
        +str case_id
        +str question
        +tuple options
        +str image_path
        +options_dict() dict
    }
    class DecisionRecord {
        <<immutable>>
        +str case_id
        +str difficulty
        +tuple members
        +str answer
        +members_list() list
    }
    class LLMClient {
        <<interface, planned>>
        +ask(prompt) str
    }
    class FakeLLMClient {
        <<planned>>
        +ask(prompt) str
    }
    class AgentTeam {
        <<ADT, planned>>
        -list members
        +route(case) DecisionRecord
        -_check_rep()
    }
    class PolicyRule {
        <<AST node, planned>>
        +str name
        +condition
        +action
    }
    class PolicyEngine {
        <<planned>>
        +evaluate(rule, case) Action
    }
    class CaseWorker {
        <<thread, planned>>
        +run()
    }
    class DecisionLog {
        <<ADT, planned, thread-safe>>
        -list records
        +add(record)
        +all() list
        -_check_rep()
    }

    LLMClient <|-- FakeLLMClient
    AgentTeam --> LLMClient : asks
    AgentTeam ..> MedicalCase : reads
    AgentTeam ..> DecisionRecord : creates
    PolicyEngine --> PolicyRule : runs
    PolicyEngine ..> MedicalCase : evaluates
    CaseWorker --> PolicyEngine : uses
    CaseWorker --> AgentTeam : calls
    CaseWorker --> DecisionLog : writes
    DecisionLog o-- DecisionRecord : holds
```

## Notes
- MedicalCase and DecisionRecord are immutable data transfer objects.
- The LLM sits behind an interface so tests use a fake and run without API calls.
- Workers share one thread-safe DecisionLog (Phase 3).