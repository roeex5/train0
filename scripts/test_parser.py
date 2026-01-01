"""
Quick test script for the event parser.

Tests parsing on the first 10 events from the Yaniv session.
"""

from pathlib import Path

from src.data.parser import EventParser, validate_coordinates


def main():
    # Path to data
    data_dir = Path(__file__).parent.parent / "data" / "Yaniv1_session_2025-12-31T10-26-33"

    print(f"Testing parser on: {data_dir}")
    print("=" * 80)

    # Initialize parser
    parser = EventParser(str(data_dir))

    # Parse all events
    events = parser.parse_all_events()

    print(f"\n✓ Parsed {len(events)} events successfully")
    print("=" * 80)

    # Show first 10 events
    print("\nFirst 10 events:")
    print("-" * 80)
    for i, event in enumerate(events[:10], 1):
        action = event.action
        print(f"\n{i}. Timestamp: {action.timestamp}ms")
        print(f"   Type: {action.action_type}")

        if action.action_type == 'MOUSE_CLICK':
            print(f"   Coords: ({action.x_norm:.4f}, {action.y_norm:.4f}) normalized")
            if action.display_bounds:
                x_pixel = action.x_norm * action.display_bounds['width'] + action.display_bounds['x']
                y_pixel = action.y_norm * action.display_bounds['height'] + action.display_bounds['y']
                print(f"           ({x_pixel:.0f}, {y_pixel:.0f}) pixels")
            print(f"   Button: {action.button}")

        elif action.action_type == 'KEYBOARD_TYPE':
            print(f"   Text: '{action.text}'")

        elif action.action_type == 'KEYBOARD_SHORTCUT':
            print(f"   Shortcut: {action.shortcut}")

        if action.window_context:
            print(f"   App: {action.window_context.get('app_name')}")
            url = action.window_context.get('url')
            if url:
                print(f"   URL: {url[:60]}...")

    # Get statistics
    print("\n" + "=" * 80)
    print("Dataset Statistics:")
    print("-" * 80)
    stats = parser.get_event_statistics(events)

    print(f"Total events: {stats['total_events']}")
    print(f"Session ID: {stats['session_id']}")
    print(f"Duration: {stats['total_duration_hours']:.2f} hours")
    print(f"Avg event spacing: {stats['avg_event_spacing_ms']/1000:.1f} seconds")

    print("\nAction type distribution:")
    for action_type, count in stats['action_types'].items():
        percentage = (count / stats['total_events']) * 100
        print(f"  {action_type}: {count} ({percentage:.1f}%)")

    if stats.get('button_counts'):
        print("\nMouse button distribution:")
        for button, count in stats['button_counts'].items():
            print(f"  {button}: {count}")

    # Validate coordinates
    print("\n" + "=" * 80)
    print("Coordinate Validation:")
    print("-" * 80)
    issues = validate_coordinates(events)

    if issues['out_of_range']:
        print(f"⚠ {len(issues['out_of_range'])} events with out-of-range coordinates")
        for issue in issues['out_of_range'][:3]:
            print(f"  - Timestamp {issue['timestamp']}: ({issue['x_norm']}, {issue['y_norm']})")
    else:
        print("✓ All coordinates are in valid [0, 1] range")

    if issues['missing_coords']:
        print(f"⚠ {len(issues['missing_coords'])} events with missing coordinates")
    else:
        print("✓ No missing coordinates")

    # Test filtering
    print("\n" + "=" * 80)
    print("Filter Test:")
    print("-" * 80)
    mouse_events = parser.filter_events_by_type(events, 'MOUSE_CLICK')
    keyboard_type_events = parser.filter_events_by_type(events, 'KEYBOARD_TYPE')
    keyboard_shortcut_events = parser.filter_events_by_type(events, 'KEYBOARD_SHORTCUT')

    print(f"Mouse clicks: {len(mouse_events)}")
    print(f"Keyboard typing: {len(keyboard_type_events)}")
    print(f"Keyboard shortcuts: {len(keyboard_shortcut_events)}")

    print("\n" + "=" * 80)
    print("✓ Parser test completed successfully!")
    print("=" * 80)


if __name__ == '__main__':
    main()
