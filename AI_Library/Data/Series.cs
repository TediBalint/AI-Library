using AI_Library.Utils;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Linq.Expressions;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Tasks;

namespace AI_Library.Data
{
    public class Series<T> : IEnumerable<T>
    {
        private List<T> data;
        private List<dynamic> index;
        public string name;
        public List<T> Tolist() => data;
        private static int name_idx = 0;
        public int Count => data.Count;
        public int Len => data.Count;
        public IEnumerator<T> GetEnumerator()
        {
            foreach (T item in data) yield return item;
        }

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }

        public Series(List<T> _data, List<dynamic>? _index = null, string? _name = "")
        {
            data = _data;
            if (_index == null) ResetIndex();
            else index = _index;
            Debug.Assert(index!.Count == Count, "WARNING: Data doesn't have same size as index, defaulting to rangeindex");
            if (index.Count != Count) ResetIndex();
            if (_name == null) name = $"Series_{name_idx++}";
            else name = _name;
        }
        private void ResetIndex()
        {
            index = new List<dynamic>();
            for(int i = 0; i < Count; i++) index.Add(i);
        }
        public Series<T> copy(bool deepcopy = false)
        {
            if (!deepcopy) return (Series<T>)MemberwiseClone();
            else
            {
                Series<T>? obj = JsonSerializer.Deserialize<Series<T>>(JsonSerializer.Serialize(this));
                if (obj == null) throw new Exception("Jsonserialzer didn't work");
                return obj;
            }
        }
        public Series<T> unique() => new Series<T>(data.ToHashSet().ToList());
        public Series<T> sample(int count, bool shuffle = true)
        {
            Series<T> tmp = copy(true);
            if (shuffle) tmp.shuffle(true);
            return tmp.iloc($"0:{count}");
        }
        public Series<T> sample(double frac, bool shuffle = true)
        {
            Debug.Assert(frac > 0, "Frac not in [0, 1] interval");
            Debug.Assert(frac < 1, "Frac not in [0, 1] interval");
            return sample((int)(frac * Count), shuffle);
        }
        public Series<T> shuffle(bool inplace = false)
        {
            Series<T> output = copy();            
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
        public Series<T> iloc(int idx)
        {
            return new Series<T>([data[idx]], [index[idx]]);
        }
        public Series<T> iloc(string idxs)
        {
            int getSecondChar(string str)
            {
                int b = Count;
                if (int.TryParse(str, out int _b)) b = _b;
                else if (!str.Contains(",") || !str.Contains(":")) throw new Exception($"Invalid character in iloc(string): {str}");
                return b;
            }
            string[] idx_data = idxs.Split(';');
            if (idx_data.Length == 1) return iloc(int.Parse(idx_data[0]));
            
            else if (idx_data.Length == 2)
            {
                int a = int.Parse(idx_data[0]);
                int b = getSecondChar(idx_data[1]);
                return iloc(Enumerable.Range(a, b).ToList());
            }
            else if (idx_data.Length == 3)
            {
                int a = int.Parse(idx_data[0]);
                int b = getSecondChar(idx_data[1]);
                int c = int.Parse(idx_data[2]);
                List<int> _idxs = new List<int>();
                for (int i = a; i < b; i += c) _idxs.Add(i);
                return iloc(_idxs);
            }
            else throw new Exception($"Inavalid expression in iloc(string): {idxs}");
        }
        public Series<T> iloc(List<int> idx)
        {

        }
        public Series<T> loc(T value)
        {
            List<T> _data = new List<T>();
            List<dynamic> _index = new List<dynamic>();
            for (int i = 0; i < Count; i++)
            {
                if (data[i]!.Equals(value))
                {
                    _data.Add(data[i]);
                    _index.Add(index[i]);
                }
            }
            return new Series<T>(_data, _index);
        }
        public Series<T> loc(HashSet<dynamic> idxs)
        {
            List<T> _data = new List<T>();
            List<dynamic> _index = new List<dynamic>();
            for(int i = 0; i < Count; i++)
            {
                if (idxs.Contains(_index[i]))
                {
                    _data.Add(data[i]);
                    _index.Remove(index[i]);
                }
            }
            return new Series<T>(_data, _index);
        }
        public Series<T> loc(List<bool> true_labels)
        {
            List<T> _data = new List<T>();
            List<dynamic> _index = new List<dynamic>();
            for (int i = 0; i < Count; i++)
            {
                if (true_labels[i])
                {
                    _data.Add(data[i]);
                    _index.Remove(index[i]);
                }
            }
            return new Series<T>(_data, _index);
        }

    }
}
