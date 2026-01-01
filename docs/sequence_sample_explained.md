# SequenceSample Structure Explained
*Created: 2026-01-01*

## Overview

`SequenceSample` is the data structure for a single training sample. Let me explain each field and answer your questions.

---

## Structure Definition

```python
@dataclass
class SequenceSample:
    current_event: ParsedEvent      # Event with the action to predict
    history: List[ParsedEvent]      # Previous N events (NOT including current)
    target_action: Action           # The action to predict (same as current_event.action)
    screenshot_event: ParsedEvent   # The event whose screenshot to use (the one BEFORE current)
```

---

## Concrete Example

Let's say we have events 0-10, and we're building a sample for event 5 with history_length=3:

```
Timeline of events:
Event 0: t=1000ms, Screenshot_0, Action_0 (MOUSE_CLICK)
Event 1: t=2000ms, Screenshot_1, Action_1 (KEYBOARD_TYPE)
Event 2: t=3000ms, Screenshot_2, Action_2 (MOUSE_CLICK)
Event 3: t=4000ms, Screenshot_3, Action_3 (KEYBOARD_TYPE)
Event 4: t=5000ms, Screenshot_4, Action_4 (MOUSE_CLICK)
Event 5: t=6000ms, Screenshot_5, Action_5 (KEYBOARD_TYPE) ← We're predicting this!
```

**SequenceSample for Event 5:**

```python
sample = SequenceSample(
    current_event=events[5],        # Full Event 5 (t=6000ms, Action_5)
    history=[events[2], events[3], events[4]],  # Previous 3 events
    target_action=events[5].action,  # Action_5 (KEYBOARD_TYPE)
    screenshot_event=events[4]       # Event 4 (for Screenshot_4)
)
```

---

## Your Questions Answered

### Q1: Is there duplication between `current_event` and `target_action`?

**YES - This is intentional redundancy for convenience.**

- `current_event` is the **full ParsedEvent** object (contains action, screenshot_path, window_context, metadata, etc.)
- `target_action` is just the **Action** object from `current_event.action`

**Why both?**
```python
# Convenience - you can access the action directly:
action_type = sample.target_action.action_type  # Quick access

# vs needing to drill down:
action_type = sample.current_event.action.action_type  # More verbose

# We also have access to full event metadata when needed:
window_context = sample.current_event.action.window_context
```

**Should we remove the duplication?**
We could! It's a design choice. Let me know if you prefer:
- **Option A (current)**: Keep both for convenience
- **Option B (cleaner)**: Only keep `current_event`, access via `sample.current_event.action`

---

### Q2: Is `history` completely disjoint from `current_event`?

**YES - They are completely separate.**

```python
# For event 5 with history_length=3:
history = [events[2], events[3], events[4]]  # Events 2, 3, 4
current_event = events[5]                     # Event 5

# history does NOT include current_event
assert current_event not in history  # True
```

**Timeline visualization:**
```
[Event 2] [Event 3] [Event 4] | [Event 5]
 <------ history ------>       | current_event
                               ↑
                        We're here, predicting this
```

**Key point**: `history` contains the previous N events (N=3 in example), and `current_event` is the next event we're trying to predict.

---

### Q3: How many images are in this sample? Only `screenshot_event` or more?

**ONLY ONE IMAGE is loaded per sample: from `screenshot_event`**

```python
# In dataset.py __getitem__():
image_path = sample.screenshot_event.screenshot_path  # Only 1 image loaded

# This is the screenshot from the event BEFORE current_event
```

**Important**: The other events in `history` do NOT have their screenshots loaded. We only use their **action information** (text).

---

## Complete Data Flow Example

Let's trace what actually gets used for Event 5:

### Step 1: Build Sample
```python
sample = SequenceSample(
    current_event=events[5],        # Event 5: Action_5 to predict
    history=[events[2], events[3], events[4]],  # Previous 3 events
    target_action=events[5].action,  # Same as events[5].action
    screenshot_event=events[4]       # Event 4: provides the screenshot
)
```

### Step 2: Load Data in Dataset
```python
# Load ONLY the screenshot from screenshot_event
image = Image.open(sample.screenshot_event.screenshot_path)
# This is Screenshot_4 (from event 4)

# Build text prompt from history
prompt = build_prompt(sample)
# Uses: Action_2, Action_3, Action_4 (NO screenshots, just text)

# Build target
target = build_target(sample.target_action)
# This is Action_5 as JSON
```

### Step 3: What the model sees

**Input:**
```
Image: Screenshot_4 (showing screen BEFORE Action_5)

Text prompt:
"You are a computer use agent. Based on the screenshot and recent actions, predict the next action.

Recent actions:
1. [4s ago] MOUSE_CLICK at (0.28, 0.51)      ← Event 2
2. [2s ago] KEYBOARD_TYPE: "hello"           ← Event 3
3. [1s ago] MOUSE_CLICK at (0.45, 0.62)      ← Event 4

Current screenshot: [Screenshot_4]

What action should be taken next?"
```

**Output (target):**
```json
{"action_type": "KEYBOARD_TYPE", "parameters": {"text": "world"}}
```
This is Action_5.

---

## Visual Summary

```
Sample for Event 5:

┌─────────────────────────────────────────────────────────────┐
│ SequenceSample                                              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  history: [Event 2, Event 3, Event 4]                      │
│           └─> Used for TEXT ONLY (actions in prompt)       │
│                                                             │
│  screenshot_event: Event 4                                 │
│                    └─> Screenshot_4 is LOADED as image     │
│                                                             │
│  current_event: Event 5                                    │
│                 └─> Action_5 is the TARGET to predict      │
│                                                             │
│  target_action: Action_5 (same as current_event.action)   │
│                 └─> Convenience accessor                   │
│                                                             │
└─────────────────────────────────────────────────────────────┘

What gets used:
  Images loaded:     1  (Screenshot_4 from screenshot_event)
  Text in prompt:    3  (Actions from history: 2, 3, 4)
  Target to predict: 1  (Action_5 from current_event)
```

---

## Relationship Diagram

```
Events timeline:
    [0] [1] [2] [3] [4] [5] [6] ...
                 │   │   │   │
                 │   │   │   └─> current_event (Action to predict)
                 │   │   └────> screenshot_event (Image source)
                 └───┴────────> history (Text context)

For sample predicting Event 5:
  - history includes Events 2, 3, 4 (actions only, no screenshots)
  - screenshot_event is Event 4 (screenshot loaded)
  - current_event is Event 5 (action is the target)
```

---

## Key Design Points

1. ✅ **Only 1 image per sample** - from `screenshot_event` (the event before current)
2. ✅ **History is disjoint** - does NOT include `current_event`
3. ✅ **target_action is redundant** - just `current_event.action` for convenience
4. ✅ **screenshot_event ∈ history** - Yes! It's the LAST event in history (events[i-1])

---

## Why This Design?

**Prevents data leakage:**
- Model sees Screenshot_4 (state BEFORE Action_5)
- Model does NOT see Screenshot_5 (state AFTER Action_5)
- Model cannot "cheat" by seeing the result

**Provides temporal context:**
- History gives 3 previous actions
- Screenshot shows current screen state
- Together they give enough context to predict the next action

**Efficient:**
- Only 1 image loaded per sample (saves memory)
- Text is cheap (actions are small JSON strings)

---

## Suggested Improvement

To reduce redundancy, we could simplify to:

```python
@dataclass
class SequenceSample:
    screenshot_event: ParsedEvent   # Source of the screenshot
    history: List[ParsedEvent]      # Previous N events (for text context)
    target_event: ParsedEvent       # Event with action to predict

    @property
    def target_action(self):
        return self.target_event.action  # Computed property instead
```

This removes the duplication while keeping the convenience accessor.

Would you like me to implement this cleaner version?

---

## Summary Table

| Field | Type | Content | Purpose | Unique? |
|-------|------|---------|---------|---------|
| `current_event` | ParsedEvent | Full event at time T | Access to all metadata | Yes |
| `history` | List[ParsedEvent] | Events at T-N to T-1 | Text context for prompt | Yes |
| `target_action` | Action | Action at time T | Convenience accessor | No (same as current_event.action) |
| `screenshot_event` | ParsedEvent | Event at time T-1 | Image source (BEFORE action) | No (is in history) |

**Images loaded**: 1 (from screenshot_event)
**Text in prompt**: N (from history, typically 3-5 events)
**Target**: 1 (from current_event/target_action)
