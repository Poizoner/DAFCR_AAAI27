import pandas as pd
import numpy as np

print("Loading recommendation interaction records...")
df = pd.read_csv("rec_inter.csv")
df =df.rename(columns={'item_id':'video_id'})
print(df[:50])

num_users = df['user_id'].nunique()
num_videos = df['video_id'].nunique()

print(f"Total unique users: {num_users}")
print(f"Total unique videos: {num_videos}")

videos_per_user = df.groupby('user_id')['video_id'].count()

print("\n--- Videos per User Statistics ---")
print(f"Average videos per user: {videos_per_user.mean():.2f}")
print(f"Minimum videos for a user: {videos_per_user.min()}")
print(f"Maximum videos for a user: {videos_per_user.max()}")

print("\nSample of videos per user:")
print(videos_per_user.head())
filtered_df = df[df['click'] >= 1.0].copy()
MIN_VIDEO_CLICKS = 5

video_interaction_counts = filtered_df['video_id'].value_counts()

valid_video_ids = video_interaction_counts[video_interaction_counts >= MIN_VIDEO_CLICKS].index

filtered_df = filtered_df[filtered_df['video_id'].isin(valid_video_ids)].copy()

num_users_filtered = filtered_df['user_id'].nunique()
num_videos_filtered = filtered_df['video_id'].nunique()
total_interactions_filtered = len(filtered_df)
videos_per_user_filtered = filtered_df.groupby('user_id')['video_id'].count()

print(f"\n--- Final Filtering Results ---")
print(f"Total interactions before filtering: {len(df)}")
print(f"Total interactions after filtering: {total_interactions_filtered}")
print(f"Retained data ratio: {(total_interactions_filtered / len(df)) * 100:.2f}%\n")

print(f"Users remaining after filtering: {num_users_filtered} (original: {df['user_id'].nunique()})")
print(f"Videos remaining after filtering: {num_videos_filtered} (original: {df['video_id'].nunique()})")

print("\n--- Valid Videos per User After Filtering ---")
print(f"Average videos per user: {videos_per_user_filtered.mean():.2f}")
print(f"Minimum videos per user: {videos_per_user_filtered.min()}")
print(f"Maximum videos per user: {videos_per_user_filtered.max()}")
print(f"Median videos per user: {videos_per_user_filtered.median()}")


def make_sessions(data, session_th=30 * 60, is_ordered=False, user_key='user_id', item_key='video_id', time_key='timestamp'):
    """Assigns session ids to the events in data without grouping keys"""
    if not is_ordered:
        # sort data by user and time
        data.sort_values(by=[user_key, time_key], ascending=True, inplace=True)


    # compute the time difference between queries
    tdiff = np.diff(data[time_key].values)
    split_session = tdiff > session_th
    split_session = np.r_[True, split_session]
    new_user = data['user_id'].values[1:] != data['user_id'].values[:-1]
    new_user = np.r_[True, new_user]
    new_session = np.logical_or(new_user, split_session)
    # compute the session ids
    session_ids = np.cumsum(new_session)
    data['session_id'] = session_ids
    return data

interactions = make_sessions(filtered_df, session_th=30 * 60, is_ordered=False, time_key='timestamp')

print('Original data after sessionization:')
print('Num items: {}'.format(interactions.video_id.nunique()))
print('Num users: {}'.format(interactions.user_id.nunique()))
print('Num sessions: {}'.format(interactions.session_id.nunique()))
print(interactions[:50])

user_session_count = interactions.groupby('user_id')['session_id'].nunique()

print("--- Sessions per User Statistics ---")
print(f"Average sessions per user: {user_session_count.mean():.2f}")
print(f"Minimum sessions per user: {user_session_count.min()}")
print(f"Maximum sessions per user: {user_session_count.max()}")
print(f"Median sessions per user: {user_session_count.median()}\n")

session_length = interactions.groupby('session_id')['video_id'].count()

print("--- Videos per Session (Session Length) Statistics ---")
print(f"Average videos per session: {session_length.mean():.2f}")
print(f"Minimum session length: {session_length.min()}")
print(f"Maximum session length: {session_length.max()}")
print(f"Median session length: {session_length.median()}")


print("*"*80)
print("Starting filtering")

session_length = interactions.session_id.value_counts()
good_sessions = session_length[(session_length >= 5) & (session_length <= 200)].index
interactions = interactions[interactions.session_id.isin(good_sessions)]
sess_per_user = interactions.groupby('user_id')['session_id'].nunique()
good_users = sess_per_user[sess_per_user >= 5].index
interactions = interactions[interactions.user_id.isin(good_users)]
user_session_count = interactions.groupby('user_id')['session_id'].nunique()

print("--- Sessions per User Statistics ---")
print(f"Average sessions per user: {user_session_count.mean():.2f}")
print(f"Minimum sessions per user: {user_session_count.min()}")
print(f"Maximum sessions per user: {user_session_count.max()}")
print(f"Median sessions per user: {user_session_count.median()}\n")

session_length = interactions.groupby('session_id')['video_id'].count()

print("--- Videos per Session (Session Length) Statistics ---")
print(f"Average videos per session: {session_length.mean():.2f}")
print(f"Minimum session length: {session_length.min()}")
print(f"Maximum session length: {session_length.max()}")
print(f"Median session length: {session_length.median()}")


num_users_filtered = interactions['user_id'].nunique()
num_videos = interactions['video_id'].nunique()
total_interactions_filtered = len(interactions)
videos_per_user_filtered = interactions.groupby('user_id')['video_id'].count()

print(f"Users remaining after filtering: {num_users_filtered} (original: {df['user_id'].nunique()})")
print(f"Videos remaining after filtering: {num_videos} (original: {df['video_id'].nunique()})")

print("\n--- Valid Videos per User After Filtering ---")
print(f"Average videos per user: {videos_per_user_filtered.mean():.2f}")
print(f"Minimum videos per user: {videos_per_user_filtered.min()}")
print(f"Maximum videos per user: {videos_per_user_filtered.max()}")
print(f"Median videos per user: {videos_per_user_filtered.median()}")

category_df = pd.read_hdf("video_root_mapping_single.hdf", key='mapping')
category_df = category_df.rename(columns={'item_id':'video_id','first_level_category_id':'root_id'})
interactions = pd.merge(
    interactions,
    category_df[['video_id', 'root_id']],
    on='video_id',
    how='left'
)

print(interactions[:50])
missing_count = interactions['root_id'].isnull().sum()
print(f"Interactions without a matched category: {missing_count}")
print(f"Total interactions: {len(interactions)}")

interactions['root_id'] = interactions['root_id'].fillna(0)

interactions['root_id'] = interactions['root_id'].astype('int32')

print("Missing category values were filled with 0 and converted to integer type.")
print(interactions[['video_id', 'root_id']].head())


def last_session_out_split(data,
                           user_key='user_id',
                           item_key='item_id',
                           session_key='session_id',
                           time_key='ts',
                           clean_test=True,
                           min_session_length=2):
    """
    last-session-out split
    assign the last session of every user to the test set and the remaining ones to the training set
    """
    sessions = data.sort_values(by=[user_key, time_key]).groupby(user_key)[session_key]
    last_session = sessions.last()
    train = data[~data.session_id.isin(last_session.values)].copy()

    test = data[data.session_id.isin(last_session.values)].copy()
    print("&"*60)
    print(f"the question part: {train[user_key].nunique()}")
    print(f"the question part: {test[user_key].nunique()}")
    train_users = set(train[user_key].unique())
    test_users = set(test[user_key].unique())
    common_users = list(train_users & test_users)
    print(len(common_users))

    return train, test


def clean(train_data, test_data,
            user_key='user_id',
            item_key='track_id',
            session_key='session_id',
            time_key='unix_timestamp',
          ):
    train_items = train_data[item_key].unique()
    test = test_data[test_data[item_key].isin(train_items)]
    slen = test[session_key].value_counts()
    good_sessions = slen[slen >= 2].index
    test = test[test[session_key].isin(good_sessions)].copy()
    return train_data, test


train_full_sessions, test_sessions = last_session_out_split(interactions,
                                                            user_key='user_id',
                                                            item_key='video_id',
                                                            session_key='session_id',
                                                            time_key='timestamp',
                                                            clean_test=True)
train_sessions, valid_sessions = last_session_out_split(train_full_sessions,
                                                            user_key='user_id',
                                                            item_key='video_id',
                                                            session_key='session_id',
                                                            time_key='timestamp',
                                                            clean_test=True)


train_users = set(train_sessions['user_id'].unique())
valid_users = set(valid_sessions['user_id'].unique())
test_users = set(test_sessions['user_id'].unique())

print(f"Training users: {len(list(train_users))}")
print(f"Validation users: {len(list(valid_users))}")
print(f"Test users: {len(list(test_users))}")

train_track = set(train_sessions['video_id'].unique())
valid_track = set(valid_sessions['video_id'].unique())
test_track = set(test_sessions['video_id'].unique())
print(f"Training videos: {len(list(train_track))}")
print(f"Validation videos: {len(list(valid_track))}")
print(f"Test videos: {len(list(test_track))}")


user_session = train_sessions.groupby('user_id')['session_id'].nunique()
print("Sessions per user:")
print(f"Maximum: {user_session.max()}")
print(f"Minimum: {user_session.min()}")
print(f"Average: {user_session.mean():.2f}")
train_sessions_count = train_sessions['session_id'].nunique()
valid_sessions_count = valid_sessions['session_id'].nunique()
test_sessions_count = test_sessions['session_id'].nunique()

print(f"Training sessions: {train_sessions_count}")
print(f"Validation sessions: {valid_sessions_count}")
print(f"Test sessions: {test_sessions_count}")

total_sessions_count = train_sessions_count + valid_sessions_count + test_sessions_count
print(f"Total sessions in the dataset: {total_sessions_count}")
train = train_sessions
valid = valid_sessions
test = test_sessions


all_users = pd.concat([train['user_id'], valid['user_id'], test['user_id']]).unique()
all_videos = pd.concat([train['video_id'], valid['video_id'], test['video_id']]).unique()
all_session = pd.concat([train['session_id'], valid['session_id'], test['session_id']]).unique()


print(f"Global unique users: {len(all_users)}")
print(f"Global unique videos: {len(all_videos)}")
print(f"Global unique sessions: {len(all_session)}")

user_map = {old_id: new_id for new_id, old_id in enumerate(all_users, start=1)}
video_map = {old_id: new_id for new_id, old_id in enumerate(all_videos, start=1)}

def reindex_data(df):
    df = df.copy()
    df['user_id'] = df['user_id'].map(user_map)
    df['video_id'] = df['video_id'].map(video_map)
    return df

train_reindexed = reindex_data(train)
valid_reindexed = reindex_data(valid)
test_reindexed = reindex_data(test)

print(f"Train User ID range: [{train_reindexed['user_id'].min()}, {train_reindexed['user_id'].max()}]")
print(f"Train Video ID range: [{train_reindexed['video_id'].min()}, {train_reindexed['video_id'].max()}]")
print(f"Train cate ID range: [{train_reindexed['root_id'].min()}, {train_reindexed['root_id'].max()}]")
print(f"Test User ID range:  [{test_reindexed['user_id'].min()}, {test_reindexed['user_id'].max()}]")
print(f"Test Video ID range:  [{test_reindexed['video_id'].min()}, {test_reindexed['video_id'].max()}]")
print(f"Train cate ID range: [{test_reindexed['root_id'].min()}, {test_reindexed['root_id'].max()}]")
print(f"Valid User ID range: [{valid_reindexed['user_id'].min()}, {valid_reindexed['user_id'].max()}]")
print(f"Valid Video ID range: [{valid_reindexed['video_id'].min()}, {valid_reindexed['video_id'].max()}]")
print(f"Train cate ID range: [{valid_reindexed['root_id'].min()}, {valid_reindexed['root_id'].max()}]")
print(train_reindexed[:50])

columns_to_keep = ['timestamp', 'user_id', 'video_id', 'root_id', 'session_id']
rename_dict = {
    'timestamp': 'created_at',
    'video_id': 'item_id',
    'root_id': 'category_id'
}


train_final = train_reindexed[columns_to_keep].rename(columns=rename_dict)
valid_final = valid_reindexed[columns_to_keep].rename(columns=rename_dict)
test_final  = test_reindexed[columns_to_keep].rename(columns=rename_dict)
print("--- First Five Rows of Filtered Training Data ---")
print(train_final.head())
