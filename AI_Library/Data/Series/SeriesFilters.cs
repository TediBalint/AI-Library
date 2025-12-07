using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series
	{
		public Series iloc(int idx)
		{
			return new Series([data[idx]], [index[idx]]);
		}
		public Series iloc(string idxs)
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
		public Series iloc(List<int> idx)
		{
			List<double> _data = new List<double>();
			List<int> _index = new List<int>();
			foreach (int _idx in idx)
			{
				_data.Add(data[_idx]);
				_index.Add(index[_idx]);
			}
			return new Series(_data, _index);
		}
		public Series loc(double value)
		{
			List<double> _data = new List<double>();
			List<int> _index = new List<int>();
			for (int i = 0; i < Count; i++)
			{
				if (data[i]!.Equals(value))
				{
					_data.Add(data[i]);
					_index.Add(index[i]);
				}
			}
			return new Series(_data, _index);
		}
		public Series loc(HashSet<int> idxs)
		{
			List<double> _data = new List<double>();
			List<int> _index = new List<int>();
			for (int i = 0; i < Count; i++)
			{
				if (idxs.Contains(_index[i]))
				{
					_data.Add(data[i]);
					_index.Remove(index[i]);
				}
			}
			return new Series(_data, _index);
		}
		public Series loc(IEnumerable<int> idxs)
		{
			return loc(idxs.ToHashSet());
		}
		public Series loc(List<bool> true_labels)
		{
			Debug.Assert(Count == true_labels.Count, "Data size is not the same as true_labels size in loc(List<bool>)");
			List<double> _data = new List<double>();
			List<int> _index = new List<int>();
			for (int i = 0; i < Count; i++)
			{
				if (true_labels[i])
				{
					_data.Add(data[i]);
					_index.Remove(index[i]);
				}
			}
			return new Series(_data, _index);
		}
        public List<double> unique() => data.ToHashSet().ToList();

	}
}
