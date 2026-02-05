# Spatial-MoE Incremental Learning Specifications

## Task Specification
**Dataset**: S3DIS
**Model**: PTv3 + Spatial-MoE

### Phases
1.  **Base Phase**
    -   **Class IDs**: 0-9
    -   **Classes**: ceiling, floor, wall, beam, column, window, door, table, chair, sofa
    -   **Objective**: Train Backbone + Initial Experts (e.g., 4 experts).
2.  **Incremental Phase**
    -   **Class IDs**: 10-12
    -   **Classes**: bookcase, board, clutter
    -   **Objective**: Train *only* new Experts + Classifier implementation.
    -   **Constraint**: Freeze Backbone + Base Experts.

### Core Mechanisms
-   **Spatial-MoE**:
    -   **Router**: Patch-level routing, Softmax gating.
    -   **Experts**: LoRA-based (Low-Rank Adaptation) experts.
    -   **Expansion**: `expand_expert_pool()` adds new experts while freezing old ones.
-   **Stability**:
    -   **Physical Freezing**: Set `requires_grad=False` for old modules.
    -   **Routing Distillation**: Minimize KL Divergence between Old Router (frozen) and New Router distributions on old data.

### Automation
-   Output active classes at start of each phase.
-   Auto-load weights from Base phase when starting Incremental phase.
