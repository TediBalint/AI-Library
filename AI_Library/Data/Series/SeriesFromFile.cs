using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace AI_Library.Data.Series
{
	public partial class Series<TData, TIndex>
	{
		public static Series<TData> from_csv(string file_path, string sep=";") 
		{
			string fileStr = File.ReadAllText(file_path);
			string[] data = fileStr.Split(sep);
			List<TData> _data = new List<TData>();
			foreach (string str in data) _data.Add((TData)(dynamic)str);
			return new Series<TData>(_data);
		}
		public static Series<TData> from_txt(string file_path, string sep = ";") => from_csv(file_path, sep);
		public static Series<TData> from_json(string file_path)
		{
			string fileStr = File.ReadAllText(file_path);
			return new Series<TData>(JsonSerializer.Deserialize<List<TData>>(fileStr));
		}
	}
}
