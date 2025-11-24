using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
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
            for(int i = 0; i < Len; i++) index.Add(i);
        }
        public Series<T> Loc(dynamic value)
        {
            List<T> _data = new List<T>();
            List<dynamic> _index = new List<dynamic>();
            for (int i = 0;)
        }
        public Series<T> Loc(List<dynamic> indexes)
        {
            List<T> _data = new List<T>();
            for(int i = 0; i < Count)
            {
                if (index[i])
            }
            return new Series<T>()
        }
        public Series<T> Loc(List<bool> true_labels)
        {

        }

    }
}
