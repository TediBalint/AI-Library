using System;
using System.Diagnostics;
using System.Text.Json;

namespace AI_Library.Data.Series
{
    public partial class Series<TData, TIndex>
        where TData : IEquatable<TData>
        where TIndex : IEquatable<TIndex>
    {
        private List<TData> data;
        private List<TIndex> index;
        public string name;
        public List<TData> Tolist() => data;
        private static int name_idx = 0;
        public int Count => data.Count;
        public int Len => data.Count;
        public Type dtype => typeof(TData);
        public Type itype => typeof(TIndex);
        public int shape => data.Count;
        public int size => data.Count;
        public IEnumerator<TData> GetEnumerator()
        {
            foreach (TData item in data) yield return item;
        }
        public Series(List<TData> _data, List<TIndex> _index, string _name = "")
        {
            data = [.._data];
            index = [.._index];
            Debug.Assert(index?.Count == Count, "ERROR: Data doesn't have same size as index, defaulting to rangeindex");
            if (_name == string.Empty) name = $"Series_{name_idx++}";
            else name = _name;
        }
        public Series<TData, int> reset_index()
        {
            return new Series<TData>(data, [..Enumerable.Range(0, Count)]);
        }
        public Series<TData, TIndex> rename<NTIndex>(string _name)
        {
            return new Series<TData, TIndex>(data, index, _name);
        }
        public Series<TData, NTIndex> rename<NTIndex>(Func<TIndex, NTIndex> func)
            where NTIndex : IEquatable<NTIndex>
        {
            List<NTIndex> _index = new List<NTIndex>();
            for (int i = 0; i < Count; i++) _index[i] = func(index[i]);
            return new Series<TData, NTIndex>(data, _index);
        }
        public Series<TData, NTIndex> rename<NTIndex>(Dictionary<TIndex, NTIndex> map)
            where NTIndex : IEquatable<NTIndex>
        {
            return rename(x => map[x]);
		}
        public Series<TData, TIndex> copy(bool deepcopy = false)
        {
            // deepcopy doesnt work
            if (!deepcopy) return (Series<TData, TIndex>)MemberwiseClone();
            else
            {
                Series<TData, TIndex>? obj = JsonSerializer.Deserialize<Series<TData, TIndex>>(JsonSerializer.Serialize(this));
                if (obj == null) throw new Exception("Jsonserialzer didn't work");
                return obj;
            }
        }
        public Series<TData, TIndex> sample(int count, bool shuffle = true)
        {
            Series<TData, TIndex> tmp = copy(true);
            if (shuffle) tmp.shuffle(true);
            return tmp.iloc($"0:{count}");
        }
        public Series<TData, TIndex> sample(double frac, bool shuffle = true)
        {
            Debug.Assert(frac > 0, "Frac not in [0, 1] interval");
            Debug.Assert(frac < 1, "Frac not in [0, 1] interval");
            return sample((int)(frac * Count), shuffle);
        }
        public Series<TData, TIndex> shuffle(bool inplace = false)
        {
            Series<TData, TIndex> output = copy();            
            for (int i = output.data.Count - 1; i > 0; i--)
            {
                int j = Random.Shared.Next(i + 1);
                (output.data[i], output.data[j]) = (output.data[j], output.data[i]);
                (output.index[i], output.index[j]) = (output.index[j], output.index[i]);
            }
            if (inplace)
            {
                data = output.data;
                index = output.index;
            }
            return output;
        }
        
        public Series<int, TData> value_counts()
        {
            Dictionary<TData, int> counts = new Dictionary<TData, int>();
            for (int i = 0; i < Count; ++i) if (data[i] != null) counts[data[i]]++;
            return new Series<int, TData>(counts.Values.ToList(), counts.Keys.ToList(), "count");
        }
        public Series<int, TData> count_values()
        {
            return value_counts();
        }
        public Series<NTData, NTIndex> astype<NTData, NTIndex>()
            where NTData : IEquatable<NTData>
            where NTIndex : IEquatable<NTIndex>
        {
            List<NTData> _data = new List<NTData>();
            List<NTIndex> _index = new List<NTIndex>();
            for (int i = 0; i < Count; i++)
            {
                if (data[i] == null) _data.Add(default!);
                else _data.Add((NTData)Convert.ChangeType(data[i], typeof(NTData)));
				if (index[i] == null) _index.Add(default!);
				else _index.Add((NTIndex)Convert.ChangeType(index[i], typeof(NTIndex)));
			}
            return new Series<NTData, NTIndex>(_data, _index, name);
        }

		public string ToString(bool everything)
		{
			return $"name={name}\ndata=({string.Join(", ", data)})\nindex=({string.Join(", ", index)})\ndtype={dtype}";
		}
		public override string ToString()
		{
            return $"{string.Join(", ", data)}\tdtype={dtype}";
		}
		
	}
}
