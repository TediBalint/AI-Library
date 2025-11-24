using AI_Library.Model.Engine;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Dataset
{
	public class Dataset : IEnumerable<(List<Value> X, Value y)>
	{
		public List<List<Value>> X;
		public List<Value> y;

		public Dataset(List<List<Value>> _x, Func<List<Value>, Value> func)
		{
			X = _x;
			y = new List<Value>();
			for (int i = 0; i < X.Count; i++) y.Add(func(X[i]));
		}
		public Dataset((List<List<Value>>, List<Value>) values)
		{
			(X, y) = values;
		}
		public Dataset(List<List<Value>> _x, List<Value> _y)
		{
			X = _x;
			y = _y;
		}
		public (List<Value> X, Value y) this[int index]
		{
			get => (X[index], y[index]);
			set
			{
				X[index] = value.X;
				y[index] = value.y;
			}
		}
		public IEnumerator<(List<Value> X, Value y)> GetEnumerator()
		{
			for (int i = 0; i < Count; i++)
			{
				yield return (X[i], y[i]);
			}
		}

		IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
		public int Count => y.Count;
		public int Len => y.Count;
	}

}
