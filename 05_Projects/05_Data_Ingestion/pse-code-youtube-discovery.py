def get_recent_videos(api_key, skip_ids, config):
    """Tim kiem moi video bang youtube data api v3"""
    youtube = build("youtube", "v3", developerKey=api_key)
