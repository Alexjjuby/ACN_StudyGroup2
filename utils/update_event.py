def update_event_id(events):
    
    event_id = {
            'stimulus/0': 1,
            'stimulus/1': 3,
            'mask': 4,
            'response_stimulus/0': 6,
            'response_stimulus/1': 8,
            'response_PAS/1': 10,
            'response_PAS/2': 12,
            'response_PAS/3': 14,
            'response_PAS/4': 16,
            'response_auto': 32,
            'response_PAS_auto': 64
        }

    new_event_id = {}

    for e, value in event_id.items():
        if value in events:
            new_event_id[e] = value

    return new_event_id