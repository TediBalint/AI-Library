using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Json;

namespace AI_Library.Data.Series
{
    public partial class Series
    {
        private List<double> data;
        private List<int> index;
        public string name;
        public List<double> Tolist() => data;
        private static int name_idx = 0;
        public int Count => data.Count;
        public int Len => data.Count;
        public int shape => data.Count;
        public int size => data.Count;
        public int nbyte => data.Count * sizeof(double) + index.Count * sizeof(int) + name.Length * sizeof(char);
        public IEnumerator<double> GetEnumerator()
        {
            foreach (double item in data) yield return item;
        }
        public Series(List<double> _data, List<int> _index, string _name = "")
        {
            data = [.._data];
            index = [.._index];
            Debug.Assert(index?.Count == Count, "ERROR: Data doesn't have same size as index, defaulting to rangeindex");
            if (_name == string.Empty) name = $"Series_{name_idx++}";
            else name = _name;
        }
		public Series(List<double> _data, string _name = "")
		{
			data = _data;
            index = [.. Enumerable.Range(0, _data.Count)];
			if (_name == string.Empty) name = $"Series_{name_idx++}";
			else name = _name;
		}
		public Series reset_index(bool inplace)
        {
            if (inplace)
            {
                index = [.. Enumerable.Range(0, Count)];
                return this;
            }
            else return new Series(data, [.. Enumerable.Range(0, Count)]);
        }
        public Series rename(string _name)
        {
            return new Series(data, index, _name);
        }
        public Series rename(Func<int, int> func)
        {
            List<int> _index = new List<int>();
            for (int i = 0; i < Count; i++) _index[i] = func(index[i]);
            return new Series(data, _index);
        }
        public Series rename<NTIndex>(Dictionary<int, int> map)
        {
            return rename(x => map[x]);
		}
		public Series copy(bool deepcopy = false)
		{
			if (!deepcopy) return (Series)MemberwiseClone();
			return new Series(
				[.. data],
				[.. index],
				name
			);
		}
		public Series sample(int count, bool shuffle = true)
        {
            Series tmp = copy(true);
            if (shuffle) tmp.shuffle(true);
            return tmp.iloc($"0:{count}");
        }
        public Series sample(double frac, bool shuffle = true)
        {
            Debug.Assert(frac > 0, "Frac not in [0, 1] interval");
            Debug.Assert(frac < 1, "Frac not in [0, 1] interval");
            return sample((int)(frac * Count), shuffle);
        }
        public Series shuffle(bool inplace = false)
        {
            Series output = copy();            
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
        
        public Series value_counts()
        {
            Dictionary<double, int> counts = new Dictionary<double, int>();
            for (int i = 0; i < Count; ++i) if (data[i] != null) counts[data[i]]++;
            return new Series(counts.Keys.ToList(), counts.Values.ToList(), "count");
        }
        public Series count_values()
        {
            return value_counts();
        }
		public string ToString(bool everything)
		{
			return $"name={name}\ndata=({string.Join(", ", data)})\nindex=({string.Join(", ", index)})";
		}
		public override string ToString()
		{
            return $"{string.Join(", ", data)}";
		}
		
	}
}
