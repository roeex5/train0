"""
Verification script to ensure screenshots are used correctly.

Verifies that we use the screenshot from BEFORE the action, not after.

This is a one-time verification test that validates the critical design decision
that screenshots come from the previous event (i-1) when predicting action at event i.

Run this after any changes to sequence_builder.py or dataset.py to ensure
the temporal relationship is maintained correctly.

Usage:
    python tests/verify_screenshot_timing.py
"""

from pathlib import Path

from src.data.parser import EventParser
from src.data.sequence_builder import SequenceBuilder


def main():
    print("=" * 80)
    print("Screenshot Timing Verification")
    print("=" * 80)

    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    # Parse events
    parser = EventParser(str(data_dir))
    events = parser.parse_all_events()

    print(f"\nTotal events: {len(events)}")

    # Build sequences
    builder = SequenceBuilder(history_length=5)
    samples = builder.build_sequences(events)

    print(f"Total samples: {len(samples)}")
    print(f"Note: {len(events) - len(samples)} sample(s) lost (first event has no previous screenshot)")

    # Verify first few samples
    print("\n" + "=" * 80)
    print("Verification: Screenshot comes BEFORE action")
    print("=" * 80)

    for i in range(min(5, len(samples))):
        sample = samples[i]

        action_timestamp = sample.current_event.action.timestamp
        screenshot_timestamp = sample.screenshot_event.action.timestamp

        print(f"\nSample {i+1}:")
        print(f"  Action to predict: {sample.target_action.action_type} at t={action_timestamp}ms")
        print(f"  Screenshot used: from event at t={screenshot_timestamp}ms")
        print(f"  Time delta: {action_timestamp - screenshot_timestamp}ms")

        # Verify screenshot is before action
        if screenshot_timestamp >= action_timestamp:
            print(f"  ❌ ERROR: Screenshot timestamp >= action timestamp!")
            return 1
        else:
            print(f"  ✓ Correct: Screenshot is from BEFORE the action")

    # Check that screenshot_event is actually the previous event
    print("\n" + "=" * 80)
    print("Verification: Screenshot is from immediate previous event")
    print("=" * 80)

    errors = 0
    for i, sample in enumerate(samples):
        # The screenshot should be from event at index i (since samples start from event 1)
        expected_screenshot_event = events[i]

        if sample.screenshot_event.action.timestamp != expected_screenshot_event.action.timestamp:
            print(f"❌ Sample {i}: Screenshot event mismatch!")
            errors += 1

    if errors == 0:
        print(f"✓ All {len(samples)} samples use the correct screenshot (previous event)")
    else:
        print(f"❌ Found {errors} errors!")
        return 1

    # Show example with filenames
    print("\n" + "=" * 80)
    print("Example: Screenshot file vs Action file")
    print("=" * 80)

    sample = samples[10]  # Pick a sample in the middle

    print(f"\nSample details:")
    print(f"  Screenshot file: {Path(sample.screenshot_event.screenshot_path).name}")
    print(f"  Action event: {Path(sample.current_event.screenshot_path).name}")
    print(f"  Target action: {sample.target_action.action_type}")

    print("\nExplanation:")
    print(f"  We show the model the screenshot from '{Path(sample.screenshot_event.screenshot_path).name}'")
    print(f"  And ask it to predict the action that led to '{Path(sample.current_event.screenshot_path).name}'")

    print("\n" + "=" * 80)
    print("✅ All verifications passed!")
    print("=" * 80)

    print("\nConclusion:")
    print("  The model will NOT see the result of the action it's predicting.")
    print("  This is the correct setup for training a predictive agent.")

    return 0


if __name__ == '__main__':
    sys.exit(main())
